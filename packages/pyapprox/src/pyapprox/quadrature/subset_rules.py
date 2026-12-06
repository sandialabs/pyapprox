"""Tensor-product rules for any subset of variables of a product measure.

When the measure is a product ν = ν₁ ⊗ … ⊗ ν_d, integrating over a
subset S of the variables means integrating against ⊗_{i∈S} νᵢ. Given
one 1-D rule (points and weights) per variable,
:class:`TensorProductSubsetRules` returns for any subset the tensor
product of the chosen factors. Which νᵢ a factor integrates against is
fixed by whoever built it: probability weights for a marginal (e.g.
``cubature_for_marginals`` of one marginal), Lebesgue weights for an
interval (e.g. ``polynomials.univariate.gauss_rule.lebesgue_gauss_legendre``,
to marginalize a density).

A dependent measure has no such factorization; give its marginalizer a
rule for the integrated block directly.
"""

from typing import Callable, Generic, List, Sequence, Tuple

from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.cartesian import cartesian_product_samples, outer_product_weights


def _check_factors(
    factors: Sequence[Tuple[Array, Array]],
) -> Tuple[Tuple[Array, Array], ...]:
    """Return the factors as a tuple after checking each is a 1-D rule.

    Raises
    ------
    ValueError
        If there are no factors, or a factor's points are not (1, n) or
        its weights not (n,).
    """
    if len(factors) == 0:
        raise ValueError("at least one factor is required")
    for ii, (points, weights) in enumerate(factors):
        if points.ndim != 2 or points.shape[0] != 1:
            raise ValueError(
                f"factor {ii} points must be (1, n), got {tuple(points.shape)}"
            )
        if weights.shape != (points.shape[1],):
            raise ValueError(
                f"factor {ii} weights must be ({points.shape[1]},), "
                f"got {tuple(weights.shape)}"
            )
    return tuple(factors)


class TensorProductRule(Generic[Array]):
    """Tensor product of 1-D rules.

    Points vary fastest in the last variable; weights are the products of
    the factors' weights.

    Parameters
    ----------
    factors : Sequence[Tuple[Array, Array]]
        One 1-D rule per variable: points (1, n_i) and weights (n_i,).
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If there are no factors or a factor has the wrong shape.
    """

    def __init__(
        self, factors: Sequence[Tuple[Array, Array]], bkd: Backend[Array]
    ) -> None:
        checked = _check_factors(factors)
        points_1d: List[Array] = [bkd.flatten(points) for points, _ in checked]
        weights_1d: List[Array] = [weights for _, weights in checked]
        self._bkd = bkd
        self._samples = cartesian_product_samples(points_1d, bkd)
        self._weights = outer_product_weights(weights_1d, bkd)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._samples.shape[0]

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return points (nvars, nsamples) and weights (nsamples,)."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Integrate func, which returns (nqoi, nsamples); shape (nqoi, 1).

        Raises
        ------
        ValueError
            If the values are not (nqoi, nsamples).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return f"TensorProductRule(nvars={self.nvars()}, nsamples={self.nsamples()})"


class TensorProductSubsetRules(Generic[Array]):
    """Rules for any subset of the variables of a product measure.

    Parameters
    ----------
    factors : Sequence[Tuple[Array, Array]]
        One 1-D rule per variable: points (1, n_i) and weights (n_i,).
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If there are no factors or a factor has the wrong shape.
    """

    def __init__(
        self, factors: Sequence[Tuple[Array, Array]], bkd: Backend[Array]
    ) -> None:
        self._factors = _check_factors(factors)
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables of the full measure."""
        return len(self._factors)

    def __call__(self, integrate_indices: Sequence[int]) -> TensorProductRule[Array]:
        """Return the rule for the product of the chosen factors.

        Raises
        ------
        ValueError
            If the indices are empty, repeated or out of range.
        """
        indices = list(integrate_indices)
        if len(indices) == 0:
            raise ValueError("integrate_indices must not be empty")
        if len(set(indices)) != len(indices):
            raise ValueError(f"integrate_indices repeat: {indices}")
        nvars = len(self._factors)
        if any(index < 0 or index >= nvars for index in indices):
            raise ValueError(f"integrate_indices {indices} out of range [0, {nvars})")
        return TensorProductRule([self._factors[ii] for ii in indices], self._bkd)

    def __repr__(self) -> str:
        return f"TensorProductSubsetRules(nvars={self.nvars()})"
