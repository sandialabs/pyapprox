"""A 1-D rule paired with the reference measure it integrates against."""

from typing import Generic, Tuple, TypeVar

from pyapprox.quadrature.measures import ReferenceMeasure
from pyapprox.quadrature.tensor_product import UnivariateRule
from pyapprox.util.backends.protocols import Array, Backend

M_co = TypeVar("M_co", bound=ReferenceMeasure, covariant=True)


class ReferenceRule1D(Generic[Array, M_co]):
    """A 1-D rule with a fixed number of points and a declared measure.

    Any rule ``rule(npoints) -> (points (1, n), weights (n, 1))`` with
    probability weights, such as ``AffineGaussRule(LegendrePolynomial1D
    (bkd))`` for the uniform measure on [-1, 1], becomes a
    ``ReferenceRuleProtocol`` that a ``Cubature`` or ``ChangeOfMeasure``
    can map. The caller states the measure; it is not inferred.

    Parameters
    ----------
    rule : UnivariateRule[Array]
        The 1-D rule.
    npoints : int
        Number of points.
    measure : M_co
        The measure the rule's weights integrate against; one variable.
    bkd : Backend[Array]
        Computational backend.

    Raises
    ------
    ValueError
        If ``npoints`` is not positive or ``measure`` is not 1-D.
    """

    def __init__(
        self,
        rule: UnivariateRule[Array],
        npoints: int,
        measure: M_co,
        bkd: Backend[Array],
    ) -> None:
        if npoints < 1:
            raise ValueError(f"npoints must be positive, got {npoints}")
        if measure.nvars != 1:
            raise ValueError(f"measure must have one variable, got {measure.nvars}")
        self._bkd = bkd
        self._measure = measure
        points, weights = rule(npoints)
        self._points = bkd.reshape(points, (1, -1))
        self._weights = bkd.flatten(weights)

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def reference_measure(self) -> M_co:
        """Return the declared measure."""
        return self._measure

    def nvars(self) -> int:
        """Return 1."""
        return 1

    def nsamples(self) -> int:
        """Return the number of points."""
        return self._points.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        """Return points (1, n) and weights (n,)."""
        return self._bkd.copy(self._points), self._bkd.copy(self._weights)

    def __repr__(self) -> str:
        return f"ReferenceRule1D(measure={self._measure!r}, npoints={self.nsamples()})"
