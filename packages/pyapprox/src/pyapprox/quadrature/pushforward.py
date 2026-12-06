"""Cubature as a reference rule pushed forward by a transform.

A reference rule supplies points on a reference domain and probability
weights for a reference measure mu. A transform T maps those points to
the physical domain. Because the weights of a pushforward are unchanged,
the mapped points with the same weights integrate against T#mu::

    sum_i w_i f(T(x_i)) ~ int f d(T#mu)

Any measurable map gives a valid pushforward, so a transform takes
points only and checks no measure. Which distribution T#mu is follows
from how the caller built the rule and the map; constructors that pair a
distribution with its rule derive both from one owner.

The weights are never rescaled here. An integral against another measure
nu is the caller's: wrap the integrand with the density ratio dnu/d(T#mu)
(the box volume for the Lebesgue measure on a box).

A sequence that grows on request (quasi-Monte Carlo points, a Latin
hypercube design) is mapped the same way by :class:`CubatureSequence`.
For a joint distribution with an inverse CDF::

    CubatureSequence(SobolSampler(nvars, bkd), InverseCDFTransform(joint))
"""

from dataclasses import dataclass
from typing import Callable, Generic, Protocol, Tuple, TypeVar, runtime_checkable

from pyapprox.quadrature.measures import ReferenceMeasure
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend

M = TypeVar("M", bound=ReferenceMeasure)
M_co = TypeVar("M_co", bound=ReferenceMeasure, covariant=True)


@runtime_checkable
class ReferenceRuleProtocol(Protocol, Generic[Array, M_co]):
    """Points and probability weights for a declared reference measure."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def reference_measure(self) -> M_co:
        """Return the measure the weights integrate against."""
        ...

    def nvars(self) -> int:
        """Return the number of variables."""
        ...

    def nsamples(self) -> int:
        """Return the number of points."""
        ...

    def __call__(self) -> Tuple[Array, Array]:
        """Return points (nvars, nsamples) and weights (nsamples,) summing to 1."""
        ...


@runtime_checkable
class ReferenceSequenceProtocol(Protocol, Generic[Array, M_co]):
    """A point set that grows on request, for a declared reference measure.

    Successive calls to :meth:`sample` continue the sequence; :meth:`reset`
    returns it to its start.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def reference_measure(self) -> M_co:
        """Return the measure the points approximate."""
        ...

    def nvars(self) -> int:
        """Return the number of variables."""
        ...

    def sample(self, nsamples: int) -> Tuple[Array, Array]:
        """Return the next points (nvars, nsamples) and weights (nsamples,)."""
        ...

    def reset(self) -> None:
        """Return the sequence to its first point."""
        ...


@runtime_checkable
class CubatureTransformProtocol(Protocol, Generic[Array]):
    """Maps reference points to the physical domain."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the number of variables."""
        ...

    def map_from_canonical(self, samples: Array) -> Array:
        """Map reference points (nvars, n) to physical points (nvars, n)."""
        ...


@dataclass(frozen=True)
class PushforwardMeasure(Generic[Array, M]):
    """The measure T#mu: ``reference`` mapped by ``transform``."""

    reference: M
    transform: CubatureTransformProtocol[Array]


class Cubature(Generic[Array, M]):
    """A reference rule whose points are mapped by a transform.

    The weights are the reference rule's, unchanged, so the rule
    integrates against the pushforward of the reference measure, which
    :meth:`measure` returns.

    Parameters
    ----------
    rule : ReferenceRuleProtocol[Array, M]
        Points and probability weights for the reference measure.
    transform : CubatureTransformProtocol[Array]
        Map from the reference domain to the physical domain.

    Raises
    ------
    TypeError
        If an argument does not satisfy its protocol.
    ValueError
        If the rule and the transform differ in their number of variables.
    """

    def __init__(
        self,
        rule: ReferenceRuleProtocol[Array, M],
        transform: CubatureTransformProtocol[Array],
    ) -> None:
        if not isinstance(rule, ReferenceRuleProtocol):
            raise TypeError(
                f"rule must satisfy ReferenceRuleProtocol, got {type(rule).__name__}"
            )
        if not isinstance(transform, CubatureTransformProtocol):
            raise TypeError(
                "transform must satisfy CubatureTransformProtocol, "
                f"got {type(transform).__name__}"
            )
        if rule.nvars() != transform.nvars():
            raise ValueError(
                f"rule has {rule.nvars()} variables, transform has {transform.nvars()}"
            )
        self._bkd = rule.bkd()
        self._measure = PushforwardMeasure(rule.reference_measure(), transform)
        reference_samples, self._weights = rule()
        self._samples = transform.map_from_canonical(reference_samples)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def measure(self) -> PushforwardMeasure[Array, M]:
        """Return the measure the rule integrates against."""
        return self._measure

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._measure.reference.nvars

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return physical points (nvars, nsamples) and weights (nsamples,)."""
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        """Integrate ``func`` against :meth:`measure`.

        Parameters
        ----------
        func : Callable[[Array], Array]
            Maps physical points (nvars, nsamples) to values
            (nqoi, nsamples).

        Returns
        -------
        Array
            The estimate. Shape: (nqoi, 1)

        Raises
        ------
        ValueError
            If the values are not (nqoi, nsamples).
        """
        return quadrature_sum(func(self._samples), self._weights, self._bkd)

    def __repr__(self) -> str:
        return (
            f"Cubature(reference={self._measure.reference!r}, "
            f"nsamples={self.nsamples()})"
        )


class CubatureSequence(Generic[Array, M]):
    """A reference sequence whose points are mapped by a transform.

    The weights are the sequence's, unchanged, so the points approximate
    the pushforward of the reference measure, which :meth:`measure`
    returns. Each call to :meth:`sample` continues the sequence.

    Parameters
    ----------
    sequence : ReferenceSequenceProtocol[Array, M]
        Points and probability weights for the reference measure.
    transform : CubatureTransformProtocol[Array]
        Map from the reference domain to the physical domain.

    Raises
    ------
    TypeError
        If an argument does not satisfy its protocol.
    ValueError
        If the sequence and the transform differ in their number of
        variables.
    """

    def __init__(
        self,
        sequence: ReferenceSequenceProtocol[Array, M],
        transform: CubatureTransformProtocol[Array],
    ) -> None:
        if not isinstance(sequence, ReferenceSequenceProtocol):
            raise TypeError(
                "sequence must satisfy ReferenceSequenceProtocol, "
                f"got {type(sequence).__name__}"
            )
        if not isinstance(transform, CubatureTransformProtocol):
            raise TypeError(
                "transform must satisfy CubatureTransformProtocol, "
                f"got {type(transform).__name__}"
            )
        if sequence.nvars() != transform.nvars():
            raise ValueError(
                f"sequence has {sequence.nvars()} variables, "
                f"transform has {transform.nvars()}"
            )
        self._sequence = sequence
        self._transform = transform
        self._measure = PushforwardMeasure(sequence.reference_measure(), transform)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._sequence.bkd()

    def measure(self) -> PushforwardMeasure[Array, M]:
        """Return the measure the points approximate."""
        return self._measure

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._measure.reference.nvars

    def sample(self, nsamples: int) -> Tuple[Array, Array]:
        """Return the next physical points (nvars, nsamples) and weights (nsamples,)."""
        reference_samples, weights = self._sequence.sample(nsamples)
        return self._transform.map_from_canonical(reference_samples), weights

    def reset(self) -> None:
        """Return the sequence to its first point."""
        self._sequence.reset()

    def __repr__(self) -> str:
        return f"CubatureSequence(reference={self._measure.reference!r})"
