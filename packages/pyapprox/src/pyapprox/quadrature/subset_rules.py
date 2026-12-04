"""Tensor-product rules for any subset of variables of a product measure.

When the measure is a product ν = ν₁ ⊗ … ⊗ ν_d, integrating over a
subset S of the variables means integrating against ⊗_{i∈S} νᵢ. Given
one 1-D rule per variable, each declaring the measure it integrates
against, :class:`TensorProductSubsetRules` returns for any subset the
tensor product of the chosen factors, whose ``measure()`` is the
:class:`ProductMeasure` of theirs. The factors may be any 1-D rules that
state their measure: a ``Cubature`` of a 1-D reference rule (a
probability measure), or a ``ChangeOfMeasure`` with a ``Lebesgue``
target (the length of an interval).

A dependent measure has no such factorization; give its marginalizer a
rule for the integrated block directly.
"""

from dataclasses import dataclass
from typing import (
    Callable,
    Generic,
    List,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
    runtime_checkable,
)

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.change_of_measure import (
    ChangeOfMeasure,
    Lebesgue,
    TargetDensityProtocol,
)
from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.cartesian import cartesian_product_samples, outer_product_weights

M = TypeVar("M")
M_co = TypeVar("M_co", covariant=True)


@runtime_checkable
class MeasuredRule1DProtocol(Protocol, Generic[Array, M_co]):
    """A 1-D rule that states the measure its weights integrate against."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the number of variables (1)."""
        ...

    def measure(self) -> M_co:
        """Return the measure the rule integrates against."""
        ...

    def __call__(self) -> Tuple[Array, Array]:
        """Return points (1, n) and weights (n,)."""
        ...


@dataclass(frozen=True)
class ProductMeasure(Generic[M]):
    """The product of the factors' measures, in variable order."""

    factors: Tuple[M, ...]


class TensorProductRule(Generic[Array, M]):
    """Tensor product of 1-D rules, integrating against their product measure.

    Points vary fastest in the last variable.

    Parameters
    ----------
    factors : Sequence[MeasuredRule1DProtocol[Array, M]]
        One 1-D rule per variable.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self, factors: Sequence[MeasuredRule1DProtocol[Array, M]], bkd: Backend[Array]
    ) -> None:
        points_1d: List[Array] = []
        weights_1d: List[Array] = []
        for factor in factors:
            points, weights = factor()
            points_1d.append(bkd.flatten(points))
            weights_1d.append(weights)
        self._bkd = bkd
        self._measure = ProductMeasure(tuple(factor.measure() for factor in factors))
        self._samples = cartesian_product_samples(points_1d, bkd)
        self._weights = outer_product_weights(weights_1d, bkd)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def measure(self) -> ProductMeasure[M]:
        """Return the product of the factors' measures."""
        return self._measure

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


class TensorProductSubsetRules(Generic[Array, M]):
    """Rules for any subset of the variables of a product measure.

    Parameters
    ----------
    factors : Sequence[MeasuredRule1DProtocol[Array, M]]
        One 1-D rule per variable, each declaring its measure νᵢ.

    Raises
    ------
    TypeError
        If a factor does not satisfy ``MeasuredRule1DProtocol``.
    ValueError
        If there are no factors or a factor is not 1-D.
    """

    def __init__(self, factors: Sequence[MeasuredRule1DProtocol[Array, M]]) -> None:
        if len(factors) == 0:
            raise ValueError("at least one factor is required")
        for ii, factor in enumerate(factors):
            if not isinstance(factor, MeasuredRule1DProtocol):
                raise TypeError(
                    f"factor {ii} must satisfy MeasuredRule1DProtocol, "
                    f"got {type(factor).__name__}"
                )
            if factor.nvars() != 1:
                raise ValueError(f"factor {ii} has {factor.nvars()} variables, not 1")
        self._factors = tuple(factors)
        self._bkd = factors[0].bkd()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of variables of the full measure."""
        return len(self._factors)

    def __call__(self, integrate_indices: Sequence[int]) -> TensorProductRule[Array, M]:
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


def lebesgue_box_subset_rules(
    domain: Array, npoints_1d: Sequence[int], bkd: Backend[Array]
) -> TensorProductSubsetRules[Array, TargetDensityProtocol[Array]]:
    """Return subset rules for the Lebesgue measure on a box.

    Factor i is the ``npoints_1d[i]``-point Gauss-Legendre rule mapped
    onto ``[domain[i, 0], domain[i, 1]]`` and reweighted to the Lebesgue
    measure, so a subset rule's weights sum to the subset's volume.
    Use it to marginalize a density: integrating a pdf over some
    variables of a box leaves the marginal density of the others.

    Parameters
    ----------
    domain : Array
        Bounds [lb, ub] per variable. Shape: (nvars, 2)
    npoints_1d : Sequence[int]
        Number of Gauss points per variable.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``domain`` and ``npoints_1d`` differ in length.
    """
    if domain.shape[0] != len(npoints_1d):
        raise ValueError(
            f"domain has {domain.shape[0]} variables, "
            f"npoints_1d has {len(npoints_1d)} entries"
        )
    factors: List[MeasuredRule1DProtocol[Array, TargetDensityProtocol[Array]]] = []
    for ii, npoints in enumerate(npoints_1d):
        reference = ReferenceRule1D(
            AffineGaussRule(LegendrePolynomial1D(bkd)),
            npoints,
            UniformSymmetricCube(1),
            bkd,
        )
        interval = BoxTransform(domain[ii : ii + 1], bkd)
        factors.append(ChangeOfMeasure(reference, interval, Lebesgue(bkd)))
    return TensorProductSubsetRules(factors)
