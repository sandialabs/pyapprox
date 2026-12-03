"""Tensor product quadrature factory for Lebesgue-measure integration.

Provides a factory that builds tensor product quadrature rules for
arbitrary subsets of variables, using Gauss-Legendre rules mapped to
the domain of each variable.

This factory is designed for **Lebesgue-measure integration** (e.g.,
function marginalization), NOT for computing expectations E[f(X)]
w.r.t. probability distributions. For the latter, use
:func:`~pyapprox.surrogates.affine.marginal_quadrature.gauss_rule_for_marginal`
with :class:`~pyapprox.quadrature.TensorProductQuadratureRule`.
"""

from typing import Callable, Generic, List, Tuple

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.quadrature.tensor_product import (
    TensorProductQuadratureRule,
)
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend


class _LebesgueMappedQuadratureRule(Generic[Array]):
    """Tensor product rule with Lebesgue-measure weights.

    Uses Gauss-Legendre rules mapped to each interval to produce
    quadrature points in the physical domain, then scales weights by the
    domain volume so that they integrate against the Lebesgue measure.

    Parameters
    ----------
    tp_rule : TensorProductQuadratureRule[Array]
        Tensor product rule with samples in physical domain and
        probability-measure weights (summing to 1).
    volume : float
        Domain volume = prod(ub_i - lb_i).
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        tp_rule: TensorProductQuadratureRule[Array],
        volume: float,
        bkd: Backend[Array],
    ):
        self._bkd = bkd
        samples, weights = tp_rule()
        self._nvars = samples.shape[0]
        self._samples = samples
        self._weights = weights * volume

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def nsamples(self) -> int:
        """Return the number of quadrature samples."""
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return quadrature samples and weights.

        Returns
        -------
        Tuple[Array, Array]
            (samples, weights) with shapes (nvars, nsamples) and (nsamples,).
        """
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Integrate a function using this quadrature rule.

        Parameters
        ----------
        func : Callable[[Array], Array]
            Function mapping (nvars, nsamples) -> (nqoi, nsamples).

        Returns
        -------
        Array
            Integral estimate of shape (nqoi, 1).

        Raises
        ------
        ValueError
            If the values are not (nqoi, nsamples).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)


class TensorProductQuadratureFactory(Generic[Array]):
    """Factory building Lebesgue-measure quadrature rules for variable subsets.

    Uses Gauss-Legendre rules mapped affinely to the domain of each
    variable. The resulting weights are scaled by the domain volume so
    that they integrate against the Lebesgue measure.

    This factory is intended for **function marginalization**, where one
    integrates out a subset of variables with respect to the Lebesgue
    measure. For computing expectations E[f(X)] w.r.t. probability
    distributions, use
    :func:`~pyapprox.surrogates.affine.marginal_quadrature.gauss_rule_for_marginal`
    with
    :class:`~pyapprox.quadrature.TensorProductQuadratureRule`
    instead.

    Parameters
    ----------
    npoints_1d : List[int]
        Number of quadrature points per variable.
    domain : Array
        Shape (nvars, 2) with [lb, ub] per variable.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        npoints_1d: List[int],
        domain: Array,
        bkd: Backend[Array],
    ):
        self._npoints_1d = npoints_1d
        self._domain = domain
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def __call__(
        self, integrate_indices: List[int]
    ) -> _LebesgueMappedQuadratureRule[Array]:
        """Build a quadrature rule for the specified variable indices.

        Parameters
        ----------
        integrate_indices : List[int]
            Indices of variables to integrate out.

        Returns
        -------
        _LebesgueMappedQuadratureRule[Array]
            Quadrature rule with Lebesgue-measure weights on the domain
            of the specified variables.
        """
        bkd = self._bkd
        npts = [self._npoints_1d[i] for i in integrate_indices]

        # Gauss-Legendre on each variable's interval, weights summing to 1
        rules = []
        volume = 1.0
        for i in integrate_indices:
            lb_i = bkd.to_float(self._domain[i, 0])
            ub_i = bkd.to_float(self._domain[i, 1])
            rules.append(
                AffineGaussRule(
                    LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, lb_i, ub_i)
                )
            )
            volume *= ub_i - lb_i

        tp = TensorProductQuadratureRule(bkd, rules, npts)
        return _LebesgueMappedQuadratureRule(tp, volume, bkd)
