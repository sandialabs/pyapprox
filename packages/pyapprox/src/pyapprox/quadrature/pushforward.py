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
nu is the caller's: reweight with
:func:`~pyapprox.quadrature.change_of_measure.change_of_measure`, or
multiply by the box volume for the Lebesgue measure on a box.

A fixed rule is two arrays, so :func:`pushforward` is a function. A
sequence that grows on request (quasi-Monte Carlo points, a Latin
hypercube design) owns its position and is mapped by
:class:`CubatureSequence`. For a joint distribution with an inverse
CDF::

    CubatureSequence(SobolSampler(nvars, bkd), InverseCDFTransform(joint))
"""

from typing import Generic, Protocol, Tuple, runtime_checkable

from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class ReferenceSequenceProtocol(Protocol, Generic[Array]):
    """A point set with probability weights that grows on request.

    Successive calls to :meth:`sample` continue the sequence; :meth:`reset`
    returns it to its start.
    """

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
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


def pushforward(
    points: Array, weights: Array, transform: CubatureTransformProtocol[Array]
) -> Tuple[Array, Array]:
    """Map a reference rule's points by ``transform``, keeping its weights.

    Parameters
    ----------
    points : Array
        Reference points. Shape: (nvars, nsamples)
    weights : Array
        Probability weights for the reference measure. Shape: (nsamples,)
    transform : CubatureTransformProtocol[Array]
        Map from the reference domain to the physical domain.

    Returns
    -------
    points : Array
        Physical points. Shape: (nvars, nsamples)
    weights : Array
        The given weights. Shape: (nsamples,)

    Raises
    ------
    TypeError
        If ``transform`` does not satisfy ``CubatureTransformProtocol``.
    ValueError
        If ``points`` is not (transform.nvars(), n) or ``weights`` is not
        (n,).
    """
    if not isinstance(transform, CubatureTransformProtocol):
        raise TypeError(
            "transform must satisfy CubatureTransformProtocol, "
            f"got {type(transform).__name__}"
        )
    if points.ndim != 2 or points.shape[0] != transform.nvars():
        raise ValueError(
            f"points must have shape ({transform.nvars()}, n), "
            f"got {tuple(points.shape)}"
        )
    if weights.shape != (points.shape[1],):
        raise ValueError(
            f"weights must have shape ({points.shape[1]},), got {tuple(weights.shape)}"
        )
    return transform.map_from_canonical(points), weights


class CubatureSequence(Generic[Array]):
    """A reference sequence whose points are mapped by a transform.

    The weights are the sequence's, unchanged, so the mapped points
    approximate the pushforward by the transform of the measure the
    sequence approximates. Each call to :meth:`sample` continues the
    sequence.

    Parameters
    ----------
    sequence : ReferenceSequenceProtocol[Array]
        Points and probability weights on the reference domain.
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
        sequence: ReferenceSequenceProtocol[Array],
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

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._sequence.bkd()

    def nvars(self) -> int:
        """Return the number of variables."""
        return self._sequence.nvars()

    def sample(self, nsamples: int) -> Tuple[Array, Array]:
        """Return the next physical points (nvars, nsamples) and weights (nsamples,)."""
        reference_samples, weights = self._sequence.sample(nsamples)
        return self._transform.map_from_canonical(reference_samples), weights

    def reset(self) -> None:
        """Return the sequence to its first point."""
        self._sequence.reset()

    def __repr__(self) -> str:
        return (
            f"CubatureSequence(sequence={self._sequence!r}, "
            f"transform={self._transform!r})"
        )
