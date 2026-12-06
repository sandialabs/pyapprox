"""Gauss quadrature on an affine image of a polynomial's domain.

A Gauss rule of an orthonormal polynomial integrates against the
polynomial's measure on its canonical domain. Mapping its points through
an affine transform gives the rule for the image of that measure, for
example Gauss-Legendre on any interval or Gauss-Hermite for any location
and scale. :class:`AffineGaussRule` packages that as a 1-D rule
``rule(npoints) -> (points, weights)`` that needs no distribution object.

Example
-------
>>> from pyapprox.util.backends.numpy import NumpyBkd
>>> from pyapprox.polynomials.univariate.globalpoly import (
...     LegendrePolynomial1D,
... )
>>> from pyapprox.polynomials.univariate.transforms import (
...     BoundedAffineTransform1D,
... )
>>> bkd = NumpyBkd()
>>> rule = AffineGaussRule(
...     LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 0.0, 2.0)
... )
>>> points, weights = rule(3)  # Gauss-Legendre on [0, 2], weights sum to 1

:func:`lebesgue_gauss_legendre` gives Gauss-Legendre on an interval with
weights for the Lebesgue measure (summing to its length), for integrals
such as marginalizing a density.
"""

from typing import Generic, Optional, Protocol, Tuple, runtime_checkable

from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.polynomials.univariate.transforms import (
    Univariate1DTransformProtocol,
)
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


@runtime_checkable
class GaussPolynomialProtocol(Protocol, Generic[Array]):
    """An orthonormal polynomial, as its Gauss rule uses it."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nterms(self) -> int:
        """Return the number of basis terms."""
        ...

    def set_nterms(self, nterms: int) -> None:
        """Set the number of basis terms."""
        ...

    def gauss_quadrature_rule(self, npoints: int) -> Tuple[Array, Array]:
        """Return points (1, npoints) and weights (npoints, 1)."""
        ...


class AffineGaussRule(Generic[Array]):
    """Gauss rule of an orthonormal polynomial, mapped by an affine transform.

    Calling the rule with ``npoints`` returns the polynomial's
    ``npoints``-point Gauss rule with its points mapped from the canonical
    domain by ``transform``. The weights are the polynomial's probability
    weights, which an affine map leaves unchanged.

    The rule owns ``polynomial``: it raises the polynomial's number of
    terms to ``npoints`` when asked for more points, so pass a polynomial
    that no basis shares.

    An instance holds only the polynomial and the transform, so it pickles
    whenever they do, unlike a lambda or a closure.

    Parameters
    ----------
    polynomial : GaussPolynomialProtocol[Array]
        Orthonormal polynomial on its canonical domain.
    transform : Univariate1DTransformProtocol[Array], optional
        Maps the target domain to the canonical one. ``None`` leaves the
        points on the polynomial's own domain.
    """

    def __init__(
        self,
        polynomial: GaussPolynomialProtocol[Array],
        transform: Optional[Univariate1DTransformProtocol[Array]] = None,
    ) -> None:
        if not isinstance(polynomial, GaussPolynomialProtocol):
            raise TypeError(
                "polynomial must satisfy GaussPolynomialProtocol, "
                f"got {type(polynomial).__name__}"
            )
        if transform is not None and not isinstance(
            transform, Univariate1DTransformProtocol
        ):
            raise TypeError(
                "transform must satisfy Univariate1DTransformProtocol, "
                f"got {type(transform).__name__}"
            )
        self._polynomial = polynomial
        self._transform = transform

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._polynomial.bkd()

    def __call__(self, npoints: int) -> Tuple[Array, Array]:
        """Return the mapped Gauss rule.

        Parameters
        ----------
        npoints : int
            Number of quadrature points.

        Returns
        -------
        points : Array
            Quadrature points on the target domain. Shape: (1, npoints)
        weights : Array
            Probability weights summing to 1. Shape: (npoints, 1)
        """
        if npoints < 1:
            raise ValueError(f"npoints must be positive, got {npoints}")
        if self._polynomial.nterms() < npoints:
            self._polynomial.set_nterms(npoints)
        points, weights = self._polynomial.gauss_quadrature_rule(npoints)
        if self._transform is None:
            return points, weights
        return self._transform.map_from_canonical(points), weights

    def __repr__(self) -> str:
        return (
            f"AffineGaussRule(polynomial={self._polynomial!r}, "
            f"transform={self._transform!r})"
        )
