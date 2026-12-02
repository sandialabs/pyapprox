"""Laguerre orthonormal polynomials.

Laguerre polynomials are orthogonal with respect to the weight function
x^rho * exp(-x) on [0, infinity), which corresponds to the Gamma distribution.
"""

from typing import Generic, Optional

from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    extend_recurrence_rows,
)
from pyapprox.util.backends.protocols import Array, Backend


def laguerre_recurrence(
    nterms: int,
    rho: float,
    bkd: Backend[Array],
    probability: bool = True,
    start: int = 0,
) -> Array:
    """Compute rows ``start`` to ``nterms - 1`` of the Laguerre recurrence.

    Laguerre polynomials are orthogonal with respect to:
        w(x) = x^rho * exp(-x) on [0, infinity)

    This corresponds to a Gamma(rho+1, 1) distribution.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    rho : float
        Shape parameter (rho > -1).
    bkd : Backend[Array]
        Computational backend.
    probability : bool
        If True, normalize for probability measure. Default: True.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms - start, 2), or (0, 2) if
        ``start >= nterms``.
        Column 0: a_n coefficients
        Column 1: b_n coefficients
    """
    if rho <= -1:
        raise ValueError(f"rho must be > -1, got {rho}")
    if start >= nterms:
        return bkd.zeros((0, 2))

    inds = bkd.arange(start, nterms, dtype=bkd.real_dtype())
    # a_n = 2*n + 1 + rho for n >= 0
    a_col = 2.0 * inds + 1.0 + rho
    # b_n = sqrt(n * (n + rho)) for n >= 1
    b_col = bkd.sqrt(inds * (inds + rho))
    if start == 0:
        # b_0 = 1 for the probability measure, else sqrt(Gamma(1 + rho))
        if probability:
            b0 = bkd.ones((1,))
        else:
            b0 = bkd.sqrt(bkd.exp(bkd.gammaln(bkd.asarray([1.0 + rho]))))
        b_col = bkd.concatenate([b0, b_col[1:]])
    return bkd.stack([a_col, b_col], axis=1)


class LaguerreRecurrence(Generic[Array]):
    """Recurrence of the Laguerre polynomials on [0, inf).

    Weight function: w(x) = x^rho * exp(-x), the Gamma(rho + 1, 1)
    density.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    rho : float, optional
        Shape parameter (rho > -1). Default 0.0.
    """

    def __init__(self, bkd: Backend[Array], rho: float = 0.0) -> None:
        if rho <= -1:
            raise ValueError(f"rho must be > -1, got {rho}")
        self._bkd = bkd
        self._rho = rho

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def _rows(self, start: int, nterms: int) -> Array:
        return laguerre_recurrence(nterms, self._rho, self._bkd, start=start)

    def __repr__(self) -> str:
        return f"LaguerreRecurrence(rho={self._rho})"


class LaguerrePolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Laguerre orthonormal polynomial basis.

    Orthogonal with respect to the Gamma distribution weight:
        w(x) = x^rho * exp(-x) on [0, infinity)

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    rho : float
        Shape parameter (rho > -1). Default: 0.0.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> poly = LaguerrePolynomial1D(bkd, rho=0.0)
    >>> poly.set_nterms(5)
    >>> x = bkd.linspace(0.0, 10.0, 100)
    >>> values = poly(bkd.reshape(x, (1, -1)))
    """

    def __init__(
        self,
        bkd: Backend[Array],
        rho: float = 0.0,
    ) -> None:
        super().__init__(LaguerreRecurrence(bkd, rho))
