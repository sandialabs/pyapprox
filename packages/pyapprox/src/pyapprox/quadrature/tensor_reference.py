"""Tensor products of 1-D reference rules.

Each factor is a 1-D :class:`~pyapprox.quadrature.pushforward.ReferenceRuleProtocol`
(for example a :class:`~pyapprox.quadrature.univariate_reference.ReferenceRule1D`),
which states the measure its probability weights integrate against. The
tensor product integrates against the product of those measures, and
the two rules here differ only in how they declare it:

- :class:`CommonMeasureTensorRule` requires every factor to declare the
  same measure and declares its d-variate version, for example
  ``UniformSymmetricCube(d)`` from d factors on ``UniformSymmetricCube(1)``.
  The measure type is static, so mypy checks the pairing with a
  transform.
- :class:`MixedMeasureTensorRule` accepts factors on any measures and
  declares :class:`~pyapprox.quadrature.measures.ProductReference`; a
  transform accepting it checks the factors at runtime.

Points vary fastest in the last variable.
"""

import dataclasses
from typing import Generic, List, Sequence, Tuple, TypeVar

from pyapprox.quadrature.measures import ProductReference, ReferenceMeasure
from pyapprox.quadrature.pushforward import ReferenceRuleProtocol
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.cartesian import cartesian_product_samples, outer_product_weights

M = TypeVar("M", bound=ReferenceMeasure)


def _tensor_product(
    factors: Sequence[ReferenceRuleProtocol[Array, ReferenceMeasure]],
) -> Tuple[Array, Array]:
    """Check the factors and return tensor points and weights.

    Raises
    ------
    TypeError
        If a factor does not satisfy ``ReferenceRuleProtocol``.
    ValueError
        If there are no factors or a factor is not 1-D.
    """
    if len(factors) == 0:
        raise ValueError("at least one factor is required")
    for ii, factor in enumerate(factors):
        if not isinstance(factor, ReferenceRuleProtocol):
            raise TypeError(
                f"factor {ii} must satisfy ReferenceRuleProtocol, "
                f"got {type(factor).__name__}"
            )
        if factor.nvars() != 1:
            raise ValueError(f"factor {ii} has {factor.nvars()} variables, not 1")
    bkd = factors[0].bkd()
    points_1d: List[Array] = []
    weights_1d: List[Array] = []
    for factor in factors:
        points, weights = factor()
        points_1d.append(bkd.flatten(points))
        weights_1d.append(weights)
    return (
        cartesian_product_samples(points_1d, bkd),
        outer_product_weights(weights_1d, bkd),
    )


class CommonMeasureTensorRule(Generic[Array, M]):
    """Tensor product of 1-D reference rules that all declare one measure.

    Declares the d-variate version of the factors' common measure, so a
    ``Cubature`` pairing it with a transform is checked by mypy. Factors
    on different measures belong in :class:`MixedMeasureTensorRule`.

    Parameters
    ----------
    factors : Sequence[ReferenceRuleProtocol[Array, M]]
        One 1-D reference rule per variable, all declaring equal measures.

    Raises
    ------
    TypeError
        If a factor does not satisfy ``ReferenceRuleProtocol``.
    ValueError
        If there are no factors, a factor is not 1-D, or the factors
        declare different measures.
    """

    def __init__(self, factors: Sequence[ReferenceRuleProtocol[Array, M]]) -> None:
        self._samples, self._weights = _tensor_product(factors)
        first = factors[0].reference_measure()
        for ii, factor in enumerate(factors[1:], start=1):
            if factor.reference_measure() != first:
                raise ValueError(
                    f"factor {ii} declares {factor.reference_measure()!r}, "
                    f"factor 0 declares {first!r}; use MixedMeasureTensorRule"
                )
        self._bkd = factors[0].bkd()
        self._measure: M = dataclasses.replace(first, nvars=len(factors))

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def reference_measure(self) -> M:
        """Return the factors' common measure on all the variables."""
        return self._measure

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._measure.nvars

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return points (nvars, nsamples) and weights (nsamples,) summing to 1."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def __repr__(self) -> str:
        return (
            f"CommonMeasureTensorRule(measure={self._measure!r}, "
            f"nsamples={self.nsamples()})"
        )


class MixedMeasureTensorRule(Generic[Array]):
    """Tensor product of 1-D reference rules on any measures.

    Declares the :class:`~pyapprox.quadrature.measures.ProductReference`
    of the factors' measures. Its factors are not part of its type, so a
    transform accepting it checks them in ``check_reference``.

    Parameters
    ----------
    factors : Sequence[ReferenceRuleProtocol[Array, ReferenceMeasure]]
        One 1-D reference rule per variable.

    Raises
    ------
    TypeError
        If a factor does not satisfy ``ReferenceRuleProtocol``.
    ValueError
        If there are no factors or a factor is not 1-D.
    """

    def __init__(
        self, factors: Sequence[ReferenceRuleProtocol[Array, ReferenceMeasure]]
    ) -> None:
        self._samples, self._weights = _tensor_product(factors)
        self._bkd = factors[0].bkd()
        self._measure = ProductReference(
            len(factors), tuple(factor.reference_measure() for factor in factors)
        )

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def reference_measure(self) -> ProductReference:
        """Return the product of the factors' measures."""
        return self._measure

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._measure.nvars

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return points (nvars, nsamples) and weights (nsamples,) summing to 1."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def __repr__(self) -> str:
        return (
            f"MixedMeasureTensorRule(nvars={self.nvars()}, nsamples={self.nsamples()})"
        )
