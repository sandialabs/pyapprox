"""
Cholesky-based correlation matrix parameterization.

Parameterizes a correlation matrix via its Cholesky factor L where
Sigma = L L^T. Row i of L is the unit vector
``(x_i1, ..., x_i,i-1, 1) / sqrt(1 + sum_j x_ij^2)``, so every real
value of the free parameters ``x`` (``x_ij = L_ij / L_ii``) gives unit
rows (a correlation matrix) with a positive diagonal, smoothly, with no
floor: the matrix is positive definite for every parameter value.
"""

import math
from typing import Generic, List

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameter,
    HyperParameterList,
)


class CholeskyCorrelationParameterization(Generic[Array]):
    """
    Correlation matrix parameterized by a Cholesky factor.

    For a d-dimensional correlation matrix, there are d*(d-1)/2 free
    parameters, ``x_ij = L_ij / L_ii`` for j < i, unbounded; row i of L
    is ``(x_i1, ..., x_i,i-1, 1) / sqrt(1 + sum_j x_ij^2)``. The
    constructor takes the strict lower-triangular elements of L itself
    and converts them; ``hyp_list()`` holds ``x``.

    Parameters
    ----------
    chol_lower_values : Array
        Strict lower-triangular elements of L, stored row-by-row, each
        row's squares summing to less than 1. Shape: (d*(d-1)/2,)
        For d=3, the elements are [L_{10}, L_{20}, L_{21}].
    nvars : int
        Dimension of the correlation matrix.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If chol_lower_values has wrong length for the given nvars, or a
        row's squares sum to 1 or more (no positive diagonal).
    """

    def __init__(
        self,
        chol_lower_values: Array,
        nvars: int,
        bkd: Backend[Array],
    ):
        self._bkd = bkd
        self._nvars = nvars
        expected_nparams = nvars * (nvars - 1) // 2

        if chol_lower_values.shape != (expected_nparams,):
            raise ValueError(
                f"chol_lower_values must have shape ({expected_nparams},), "
                f"got {chol_lower_values.shape}"
            )

        self._hyp = HyperParameter(
            name="chol_lower_ratio",
            nparams=expected_nparams,
            values=self._ratios_from_lower(chol_lower_values),
            bounds=(-math.inf, math.inf),
            bkd=bkd,
        )
        self._hyp_list = HyperParameterList([self._hyp])

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        return self._bkd

    def nvars(self) -> int:
        """Return the dimension of the correlation matrix."""
        return self._nvars

    def nparams(self) -> int:
        """Return the number of free parameters."""
        return self._hyp.nparams()

    def hyp_list(self) -> HyperParameterList[Array]:
        """Return the hyperparameter list for optimization."""
        return self._hyp_list

    def _ratios_from_lower(self, chol_lower_values: Array) -> Array:
        """``x_ij = L_ij / L_ii`` from the strict lower elements of L,
        ``L_ii = sqrt(1 - sum_j L_ij^2)``; raises where a row has no
        positive diagonal."""
        bkd = self._bkd
        pieces: List[Array] = []
        start = 0
        for i in range(1, self._nvars):
            row = chol_lower_values[start : start + i]
            start += i
            remaining = 1.0 - bkd.sum(row * row)
            if not bkd.to_bool(remaining > 0.0):
                raise ValueError(
                    f"row {i} of chol_lower_values has squares summing to "
                    f"{bkd.to_float(1.0 - remaining)} >= 1: no positive diagonal"
                )
            pieces.append(row / bkd.sqrt(remaining))
        if not pieces:
            return bkd.zeros((0,))
        return bkd.concatenate(pieces)

    def _row_ratios(self) -> List[Array]:
        """The parameters of each row i >= 1, ``x_i1 ... x_i,i-1``."""
        values = self._hyp.get_values()
        rows: List[Array] = []
        start = 0
        for i in range(1, self._nvars):
            rows.append(values[start : start + i])
            start += i
        return rows

    def _build_cholesky_factor(self) -> Array:
        """
        Build the full Cholesky factor L from free parameters.

        Row i is ``(x_i1, ..., x_i,i-1, 1) / sqrt(1 + sum_j x_ij^2)``.
        Uses stack-based construction (no in-place mutation) to preserve
        the PyTorch autograd computation graph.

        Returns
        -------
        Array
            Lower triangular Cholesky factor. Shape: (nvars, nvars)
        """
        bkd = self._bkd
        d = self._nvars
        first = bkd.concatenate([bkd.ones((1,)), bkd.zeros((d - 1,))])
        rows = [first]
        for i, ratios in enumerate(self._row_ratios(), start=1):
            inverse_norm = 1.0 / bkd.sqrt(1.0 + bkd.sum(ratios * ratios))
            rows.append(
                bkd.concatenate(
                    [
                        ratios * inverse_norm,
                        bkd.reshape(inverse_norm, (1,)),
                        bkd.zeros((d - 1 - i,)),
                    ]
                )
            )
        return bkd.stack(rows, axis=0)

    def correlation_matrix(self) -> Array:
        """
        Compute the full correlation matrix Sigma = L L^T.

        Returns
        -------
        Array
            Correlation matrix. Shape: (nvars, nvars)
        """
        L = self._build_cholesky_factor()
        return L @ L.T

    def log_det(self) -> Array:
        """
        Compute log|Sigma| = 2 * sum(log(L_ii)).

        With ``L_ii = 1 / sqrt(1 + sum_j x_ij^2)`` this is
        ``-sum_i log1p(sum_j x_ij^2)``, formed so.

        Returns
        -------
        Array
            Log determinant as a scalar Array (preserves autograd).
        """
        bkd = self._bkd
        total = bkd.zeros(())
        for ratios in self._row_ratios():
            total = total - bkd.log1p(bkd.sum(ratios * ratios))
        return total

    def quad_form(self, z: Array) -> Array:
        """
        Compute z^T (Sigma^{-1} - I) z for each sample column.

        Uses the identity: z^T Sigma^{-1} z = ||L^{-1} z||^2
        so quad_form = ||L^{-1} z||^2 - ||z||^2.

        Parameters
        ----------
        z : Array
            Standard normal samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Quadratic form values. Shape: (nsamples,)
        """
        if z.ndim != 2:
            raise ValueError(f"Expected 2D array, got {z.ndim}D")
        if z.shape[0] != self._nvars:
            raise ValueError(f"Expected {self._nvars} variables, got {z.shape[0]}")

        L = self._build_cholesky_factor()
        # w = L^{-1} z via forward substitution
        w = self._bkd.solve_triangular(L, z, lower=True)
        # ||w||^2 - ||z||^2 per column
        return self._bkd.sum(w**2, axis=0) - self._bkd.sum(z**2, axis=0)

    def sample_transform(self, eps: Array) -> Array:
        """
        Map independent standard normals to correlated samples: z = L @ eps.

        Parameters
        ----------
        eps : Array
            Independent standard normal samples. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Correlated samples. Shape: (nvars, nsamples)
        """
        if eps.ndim != 2:
            raise ValueError(f"Expected 2D array, got {eps.ndim}D")
        if eps.shape[0] != self._nvars:
            raise ValueError(f"Expected {self._nvars} variables, got {eps.shape[0]}")

        L = self._build_cholesky_factor()
        return L @ eps

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"CholeskyCorrelationParameterization("
            f"nvars={self._nvars}, nparams={self.nparams()})"
        )
