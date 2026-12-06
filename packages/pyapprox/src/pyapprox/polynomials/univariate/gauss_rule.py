"""Gauss-Legendre on an interval for the Lebesgue measure.

A Gauss rule with probability weights on an affine image of a
polynomial's domain is the basis's own:
``TransformedBasis1D(polynomial, transform).gauss_quadrature_rule(n)``
(:mod:`pyapprox.polynomials.univariate.transformed`), after
``set_nterms(n)``. :func:`lebesgue_gauss_legendre` gives Gauss-Legendre
on an interval with weights for the Lebesgue measure (summing to its
length), for integrals such as marginalizing a density.
"""

from typing import Tuple

from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.util.backends.protocols import Array, Backend


def lebesgue_gauss_legendre(
    lower: float, upper: float, npoints: int, bkd: Backend[Array]
) -> Tuple[Array, Array]:
    """Return the Gauss-Legendre rule on [lower, upper] for the Lebesgue measure.

    The points and the weights' scale both come from the interval, so
    ``sum_i w_i f(x_i)`` approximates the integral of f over it, exactly
    for polynomials of degree below 2 ``npoints``.

    Parameters
    ----------
    lower, upper : float
        The interval; ``lower < upper``.
    npoints : int
        Number of points.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    points : Array
        Shape: (1, npoints)
    weights : Array
        Weights summing to ``upper - lower``. Shape: (npoints,)

    Raises
    ------
    ValueError
        If ``lower >= upper`` or ``npoints < 1``.
    """
    if not lower < upper:
        raise ValueError(f"lower {lower} must be below upper {upper}")
    if npoints < 1:
        raise ValueError(f"npoints must be positive, got {npoints}")
    polynomial = LegendrePolynomial1D(bkd)
    polynomial.set_nterms(npoints)
    canonical, weights = polynomial.gauss_quadrature_rule(npoints)
    width = upper - lower
    points = lower + (canonical + 1.0) * (width / 2.0)
    return points, bkd.flatten(weights) * width
