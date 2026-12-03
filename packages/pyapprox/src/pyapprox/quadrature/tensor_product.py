"""Tensor product quadrature rules.

This module provides tensor product quadrature rules that combine
univariate quadrature rules in multiple dimensions.
"""

from typing import (
    Callable,
    Generic,
    List,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.cartesian import (
    cartesian_product_samples,
    outer_product_weights,
)

UnivariateRule = Callable[[int], Tuple[Array, Array]]
"""A 1-D rule, as the tensor product uses it: ``rule(npoints)`` returns
points (1, npoints) and weights (npoints, 1)."""


@runtime_checkable
class QuadratureGrowthRuleProtocol(Protocol):
    """Maps a quadrature level to the number of points per dimension.

    Any callable taking an int level and returning an int count
    satisfies it, including the index growth rules of
    :mod:`pyapprox.multiindex`.
    """

    def __call__(self, level: int) -> int:
        """Return the number of points at ``level``."""
        ...


class TensorProductQuadratureRule(Generic[Array]):
    """Tensor product of univariate quadrature rules.

    Creates a multivariate quadrature rule by taking the tensor product
    of univariate rules with specified numbers of points per dimension.

    This is the recommended way to build quadrature rules for computing
    expectations E[f(X)] w.r.t. probability distributions. Use
    :func:`~pyapprox.surrogates.affine.marginal_quadrature.gauss_rule_for_marginal`
    to create distribution-specific univariate rules that return
    physical-domain points with probability-measure weights.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    univariate_rules : Sequence[UnivariateRule[Array]]
        Univariate quadrature rules for each dimension.
    npoints_1d : List[int]
        Number of points per dimension.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate.beta import BetaMarginal
    >>> from pyapprox.surrogates.affine.marginal_quadrature import (
    ...     gauss_rule_for_marginal,
    ... )
    >>> bkd = NumpyBkd()
    >>> marginal = BetaMarginal(2.0, 5.0, bkd, lb=0.0, ub=1.0)
    >>> rule = TensorProductQuadratureRule(
    ...     bkd,
    ...     [lambda n: gauss_rule_for_marginal(marginal, n, bkd)] * 2,
    ...     [5, 5]
    ... )
    """

    def __init__(
        self,
        bkd: Backend[Array],
        univariate_rules: Sequence[UnivariateRule[Array]],
        npoints_1d: List[int],
    ):
        self._bkd = bkd
        self._univariate_rules = univariate_rules
        self._npoints_1d = npoints_1d
        self._nvars = len(univariate_rules)

        # Precompute samples and weights
        self._samples, self._weights = self._build_tensor_product()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def nsamples(self) -> int:
        """Return the number of samples."""
        return self._samples.shape[1]

    def _build_tensor_product(self) -> Tuple[Array, Array]:
        """Build tensor product samples and weights."""
        # Get 1D rules
        samples_1d: List[Array] = []
        weights_1d: List[Array] = []

        for dim in range(self._nvars):
            npts = self._npoints_1d[dim]
            s, w = self._univariate_rules[dim](npts)
            # Ensure 1D arrays
            if s.ndim > 1:
                s = self._bkd.flatten(s)
            if w.ndim > 1:
                w = self._bkd.flatten(w)
            samples_1d.append(s)
            weights_1d.append(w)

        # Build tensor product grid, last dimension varying fastest
        samples = cartesian_product_samples(samples_1d, self._bkd)
        weights = outer_product_weights(weights_1d, self._bkd)
        return samples, weights

    def __call__(self) -> Tuple[Array, Array]:
        """Return quadrature samples and weights."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Integrate a function using this quadrature rule.

        Parameters
        ----------
        func : Callable[[Array], Array]
            Function to integrate. Takes samples (nvars, nsamples) and
            returns values (nqoi, nsamples).

        Returns
        -------
        Array
            Integral estimate of shape (nqoi, 1)

        Raises
        ------
        ValueError
            If the values are not (nqoi, nsamples).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return (
            f"TensorProductQuadratureRule(nvars={self._nvars}, "
            f"npoints_1d={self._npoints_1d}, nsamples={self.nsamples()})"
        )


class ParameterizedTensorProductQuadratureRule(Generic[Array]):
    """Tensor product quadrature parameterized by level.

    Creates tensor product quadrature rules on demand for different
    levels using a growth rule to determine points per dimension.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    univariate_rules : Sequence[UnivariateRule[Array]]
        Univariate quadrature rules for each dimension.
    growth_rule : QuadratureGrowthRuleProtocol
        Rule mapping level to number of points.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.multiindex import LinearGrowthRule
    >>> bkd = NumpyBkd()
    >>> growth = LinearGrowthRule(scale=1, shift=1)
    >>> # rule = ParameterizedTensorProductQuadratureRule(bkd, [...], growth)
    """

    def __init__(
        self,
        bkd: Backend[Array],
        univariate_rules: Sequence[UnivariateRule[Array]],
        growth_rule: QuadratureGrowthRuleProtocol,
    ):
        self._bkd = bkd
        self._univariate_rules = univariate_rules
        self._growth_rule = growth_rule
        self._nvars = len(univariate_rules)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._nvars

    def __call__(self, level: int) -> Tuple[Array, Array]:
        """Generate quadrature rule for given level.

        Parameters
        ----------
        level : int
            Quadrature level (same in all dimensions).

        Returns
        -------
        Tuple[Array, Array]
            (samples, weights) with shapes (nvars, nsamples) and (nsamples,)
        """
        npoints_1d = [self._growth_rule(level) for _ in range(self._nvars)]
        rule = TensorProductQuadratureRule(
            self._bkd,
            self._univariate_rules,
            npoints_1d,
        )
        return rule()

    def integrate(
        self,
        func: Callable[[Array], Array],
        level: int,
    ) -> Array:
        """Integrate func, which returns (nqoi, nsamples); shape (nqoi, 1)."""
        samples, weights = self(level)
        return quadrature_sum(func(samples), weights, self._bkd)

    def __repr__(self) -> str:
        return f"ParameterizedTensorProductQuadratureRule(nvars={self._nvars})"
