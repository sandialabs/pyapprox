"""
D-optimal design criterion.

D-optimal designs minimize the log determinant of the covariance matrix,
which is equivalent to maximizing the determinant of the information matrix.

For homoscedastic noise:
    objective = -log(det(M1))

For heteroscedastic noise:
    objective = log(det(M1^{-1} @ M0 @ M1^{-1}))
"""

from typing import Generic

from pyapprox.expdesign.local.protocols import DesignMatricesProtocol
from pyapprox.util.backends.protocols import Array, Backend

from .base import LocalOEDCriterionBase


class DOptimalCriterion(LocalOEDCriterionBase[Array], Generic[Array]):
    """
    D-optimal design criterion.

    Minimizes the log determinant of the parameter covariance matrix.
    This criterion has closed-form gradients for both homoscedastic
    and heteroscedastic noise models.

    Parameters
    ----------
    design_matrices : DesignMatricesProtocol[Array]
        Object that computes M0, M1 matrices from design weights.
    bkd : Backend[Array]
        Computational backend.

    Notes
    -----
    For homoscedastic noise (M0 = M1):
        objective = -log(det(M1)) = log(det(M1^{-1}))

    For heteroscedastic noise:
        objective = log(det(M1^{-1} @ M0 @ M1^{-1}))

    The objective is formulated for minimization.
    """

    def __init__(
        self,
        design_matrices: DesignMatricesProtocol[Array],
        bkd: Backend[Array],
    ) -> None:
        super().__init__(design_matrices, bkd)

    def __call__(self, design_weights: Array) -> Array:
        """
        Evaluate D-optimal criterion.

        Parameters
        ----------
        design_weights : Array
            Design weights. Shape: (nvars, 1)

        Returns
        -------
        Array
            Criterion value. Shape: (1, 1)
        """
        M1 = self._design_matrices.M1(design_weights)

        if self.is_homoscedastic():
            # log(det(M1_inv)) = -log(det(M1))
            # Use slogdet for numerical stability
            _, logdet_M1 = self._bkd.slogdet(M1)
            val = -logdet_M1
        else:
            # log(det(M1^{-1} @ M0 @ M1^{-1})) = log(det(M0)) - 2 log(det(M1)),
            # evaluated without forming an inverse
            M0 = self._design_matrices.M0(design_weights)
            _, logdet_M0 = self._bkd.slogdet(M0)
            _, logdet_M1 = self._bkd.slogdet(M1)
            val = logdet_M0 - 2 * logdet_M1

        return self._bkd.reshape(val, (1, 1))

    def jacobian(self, design_weights: Array) -> Array:
        """
        Jacobian of D-optimal criterion.

        Parameters
        ----------
        design_weights : Array
            Design weights. Shape: (nvars, 1)

        Returns
        -------
        Array
            Jacobian. Shape: (1, nvars)

        Notes
        -----
        Since M = sum_k w_k M_k, d log(det(M)) / dw_k = trace(M^{-1} @ M_k).
        Hence

            homoscedastic:    df/dw_k = -trace(M1^{-1} @ M1_k)
            heteroscedastic:  df/dw_k = trace(M0^{-1} @ M0_k)
                                        - 2 trace(M1^{-1} @ M1_k)

        The per-point matrices M0_k, M1_k come from the design matrices,
        so the same formula serves every regression type (least squares,
        quantile) without knowing how M0_k and M1_k are formed.
        """
        M1 = self._design_matrices.M1(design_weights)
        jac = -self._trace_inv_times_each(M1, self._design_matrices.M1k())
        if not self.is_homoscedastic():
            M0 = self._design_matrices.M0(design_weights)
            jac = 2 * jac + self._trace_inv_times_each(M0, self._design_matrices.M0k())
        return self._bkd.reshape(jac, (1, self.nvars()))

    def _trace_inv_times_each(self, matrix: Array, per_point: Array) -> Array:
        """
        Return trace(matrix^{-1} @ per_point[k]) for every design point k.

        Parameters
        ----------
        matrix : Array
            Symmetric positive definite matrix. Shape: (ndesign_vars, ndesign_vars)
        per_point : Array
            Per-point matrices. Shape: (ndesign_pts, ndesign_vars, ndesign_vars)

        Returns
        -------
        Array
            Traces. Shape: (ndesign_pts,)
        """
        # trace(A @ B_k) = sum_ij A_ij (B_k)_ji
        return self._bkd.einsum("ij,kji->k", self._bkd.inv(matrix), per_point)


class DOptimalLeastSquaresCriterion(DOptimalCriterion[Array], Generic[Array]):
    """
    D-optimal criterion for least squares regression.

    Alias for DOptimalCriterion when used with LeastSquaresDesignMatrices.
    """

    pass


class DOptimalQuantileCriterion(DOptimalCriterion[Array], Generic[Array]):
    """
    D-optimal criterion for quantile regression.

    Alias for DOptimalCriterion when used with QuantileDesignMatrices; the
    per-point matrices M0_k, M1_k carry the quantile weighting.
    """

    pass
