"""Base classes for linear system solvers.

This module provides abstract base classes and mixins for solvers
that find coefficients for basis expansions.
"""

from abc import ABC, abstractmethod
from typing import Generic, Optional

from pyapprox.util.backends.protocols import Array, Backend


class LinearSystemSolver(ABC, Generic[Array]):
    """Abstract base class for linear system solvers.

    Solves systems of the form: find c such that Φc ≈ y,
    where Φ is the basis matrix, c are coefficients, and y are targets.
    Solvers hold no per-solve state: sample weights are an argument of
    each ``solve`` call.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]):
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def solve(
        self, basis_matrix: Array, values: Array, weights: Optional[Array] = None
    ) -> Array:
        """Solve for coefficients.

        Parameters
        ----------
        basis_matrix : Array
            Basis matrix Φ. Shape: (nsamples, nterms)
        values : Array
            Target values y. Shape: (nsamples, nqoi)
        weights : Array, optional
            Sample weights w_i; each row of Φ and y is scaled by
            sqrt(w_i). Shape: (nsamples,). None means unweighted.

        Returns
        -------
        Array
            Coefficients c. Shape: (nterms, nqoi)

        Raises
        ------
        ValueError
            If ``weights`` does not have shape (nsamples,).
        """
        # Ensure values is 2D
        if values.ndim == 1:
            values = self._bkd.reshape(values, (-1, 1))

        if weights is not None:
            if weights.shape != (basis_matrix.shape[0],):
                raise ValueError(
                    f"weights has shape {weights.shape}, expected "
                    f"({basis_matrix.shape[0]},)"
                )
            basis_matrix, values = self._apply_weights(basis_matrix, values, weights)

        return self._solve(basis_matrix, values)

    def _apply_weights(
        self, basis_matrix: Array, values: Array, weights: Array
    ) -> tuple[Array, Array]:
        """Apply sample weights to basis matrix and values.

        Parameters
        ----------
        basis_matrix : Array
            Basis matrix. Shape: (nsamples, nterms)
        values : Array
            Target values. Shape: (nsamples, nqoi)
        weights : Array
            Sample weights. Shape: (nsamples,)

        Returns
        -------
        tuple[Array, Array]
            Weighted (basis_matrix, values).
        """
        sqrt_w = self._bkd.sqrt(weights)
        sqrt_w_col = self._bkd.reshape(sqrt_w, (-1, 1))
        return basis_matrix * sqrt_w_col, values * sqrt_w_col

    @abstractmethod
    def _solve(self, basis_matrix: Array, values: Array) -> Array:
        """Subclass implementation of solve.

        Parameters
        ----------
        basis_matrix : Array
            Basis matrix Φ. Shape: (nsamples, nterms)
        values : Array
            Target values y. Shape: (nsamples, nqoi)

        Returns
        -------
        Array
            Coefficients c. Shape: (nterms, nqoi)
        """
        ...


class SingleQoiSolverMixin:
    """Mixin for solvers that solve one QoI at a time.

    Automatically handles multi-QoI input by solving each QoI
    independently and concatenating the results.
    """

    def solve(
        self, basis_matrix: Array, values: Array, weights: Optional[Array] = None
    ) -> Array:
        """Solve for coefficients, looping over QoIs if needed.

        Parameters
        ----------
        basis_matrix : Array
            Basis matrix Φ. Shape: (nsamples, nterms)
        values : Array
            Target values y. Shape: (nsamples, nqoi)
        weights : Array, optional
            Sample weights, shared by every QoI. Shape: (nsamples,).
            None means unweighted.

        Returns
        -------
        Array
            Coefficients c. Shape: (nterms, nqoi)
        """
        if values.ndim == 1:
            values = self._bkd.reshape(values, (-1, 1))
        nqoi = values.shape[1]
        if nqoi == 1:
            return super().solve(basis_matrix, values, weights)
        cols = []
        for qi in range(nqoi):
            cols.append(super().solve(basis_matrix, values[:, qi : qi + 1], weights))
        return self._bkd.concatenate(cols, axis=1)
