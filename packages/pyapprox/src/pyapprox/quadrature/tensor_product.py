"""Tensor product quadrature rules parameterized by level.

:class:`ParameterizedTensorProductQuadratureRule` builds, for each level,
the tensor product of univariate rules with a growth rule's number of
points per dimension. A tensor rule at fixed points that declares its
measure is :class:`~pyapprox.quadrature.tensor_reference.CommonMeasureTensorRule`
or :class:`~pyapprox.quadrature.tensor_reference.MixedMeasureTensorRule`;
for expectations under marginals,
:func:`~pyapprox.surrogates.affine.marginal_quadrature.cubature_for_marginals`.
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


def _tensor_product(
    bkd: Backend[Array],
    univariate_rules: Sequence[UnivariateRule[Array]],
    npoints_1d: Sequence[int],
) -> Tuple[Array, Array]:
    """Tensor points (nvars, n) and weights (n,), last variable fastest."""
    samples_1d: List[Array] = []
    weights_1d: List[Array] = []
    for rule, npts in zip(univariate_rules, npoints_1d):
        samples, weights = rule(npts)
        samples_1d.append(bkd.flatten(samples))
        weights_1d.append(bkd.flatten(weights))
    return (
        cartesian_product_samples(samples_1d, bkd),
        outer_product_weights(weights_1d, bkd),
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
        npoints_1d = [self._growth_rule(level)] * self._nvars
        return _tensor_product(self._bkd, self._univariate_rules, npoints_1d)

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
