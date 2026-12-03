"""Hermite polynomial family.

Hermite polynomials are orthonormal on (-inf, inf) with weight function:
    w(x) = x^(2*rho) * exp(-x^2)

Special case:
    - Probabilists' Hermite: rho=0, probability=True
      Orthonormal w.r.t. standard normal distribution
"""

from typing import Generic, Optional

from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    extend_recurrence_rows,
)
from pyapprox.util.backends.protocols import Array, Backend


def hermite_recurrence(
    ncoefs: int,
    rho: Array,
    probability: bool,
    bkd: Backend[Array],
    start: int = 0,
) -> Array:
    """Compute rows ``start`` to ``ncoefs - 1`` of the Hermite recurrence.

    Parameters
    ----------
    ncoefs : int
        Number of coefficients to compute.
    rho : Array
        Hermite parameter. Use rho=0 for probabilists' Hermite.
    probability : bool
        If True, normalize for probability measure (standard normal).
    bkd : Backend[Array]
        Computational backend.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (ncoefs - start, 2), or (0, 2) if
        ``start >= ncoefs``.
    """
    standard_normal = probability and bkd.to_float(rho) == 0.0
    return _hermite_rows(ncoefs, rho, probability, standard_normal, bkd, start)


def _hermite_rows(
    ncoefs: int,
    rho: Array,
    probability: bool,
    standard_normal: bool,
    bkd: Backend[Array],
    start: int,
) -> Array:
    """Rows ``start`` to ``ncoefs - 1``; ``standard_normal`` picks the
    scaling ``b_n^2 = n`` of N(0, 1) over ``n / 2`` of exp(-x^2)."""
    if start >= ncoefs:
        return bkd.zeros((0, 2))

    b_parts = []
    if start == 0:
        if probability:
            b_parts.append(bkd.ones((1,)))
        else:
            # b_0^2 = Gamma(rho + 1/2), the mass of |x|^(2 rho) exp(-x^2)
            b_parts.append(bkd.reshape(bkd.exp(0.5 * bkd.gammaln(rho + 0.5)), (1,)))

    first_general = max(1, start)
    if ncoefs > first_general:
        rows = range(first_general, ncoefs)
        inds = bkd.asarray([float(n) for n in rows])
        # rho is added to the squared b of every odd row
        odd = bkd.asarray([float(n % 2) for n in rows])
        scale = 1.0 if standard_normal else 0.5
        b_parts.append(bkd.sqrt(scale * inds + rho * odd))

    b_col = bkd.concatenate(b_parts)
    return bkd.stack([bkd.zeros_like(b_col), b_col], axis=1)


class HermiteRecurrence(Generic[Array]):
    """Recurrence of the Hermite polynomials on (-inf, inf).

    Weight function: w(x) = |x|^(2*rho) * exp(-x^2), rescaled to the
    standard normal density when ``rho == 0`` and ``probability``. That
    choice is made here, once, from the value of ``rho``; the rows stay
    differentiable in ``rho`` on either side of it.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    rho : Array
        Hermite parameter (0-d, > -1/2); 0 for probabilists' Hermite.
    probability : bool, optional
        If True (default), use probability measure normalization.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        rho: Array,
        probability: bool = True,
    ) -> None:
        if bkd.to_float(rho) <= -0.5:
            raise ValueError(f"rho must be > -1/2, got {bkd.to_float(rho)}")
        self._bkd = bkd
        self._rho = rho
        self._probability = probability
        self._standard_normal = probability and bkd.to_float(rho) == 0.0

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def max_nterms(self) -> None:
        """Return None: the measure has infinitely many support points."""
        return None

    def _rows(self, start: int, nterms: int) -> Array:
        return _hermite_rows(
            nterms,
            self._rho,
            self._probability,
            self._standard_normal,
            self._bkd,
            start,
        )

    def __repr__(self) -> str:
        return (
            f"HermiteRecurrence(rho={self._bkd.to_float(self._rho)}, "
            f"probability={self._probability})"
        )


class HermitePolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Hermite polynomials orthonormal on (-inf, inf).

    Weight function: w(x) = x^(2*rho) * exp(-x^2)

    For the standard normal distribution, use rho=0 and prob_meas=True.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    rho : float, optional
        Hermite parameter. Default 0.0 for probabilists' Hermite.
    prob_meas : bool, optional
        If True, use probability measure normalization. Default True.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        rho: float = 0.0,
        prob_meas: bool = True,
    ) -> None:
        super().__init__(HermiteRecurrence(bkd, bkd.asarray(rho), prob_meas))
