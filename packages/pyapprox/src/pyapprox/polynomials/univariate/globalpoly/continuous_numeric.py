"""Continuous numeric orthonormal polynomials for arbitrary measures.

The recursion coefficients of a continuous measure are computed by the
predictor-corrector method, which integrates the density against the
polynomials already built. Three pieces are injected, none chosen here:

- the measure, any :class:`ContinuousMeasureProtocol`. It must already
  live on the polynomial's canonical domain: compose a marginal with an
  affine map through :class:`AffineImageMeasure` (the pairing in
  ``pyapprox.surrogates.pairing.marginal_bases`` does this with the same
  transform it uses to map samples);
- the integrator, any stateless :class:`IntegratorProtocol`;
- the algorithm, by which recurrence is passed to
  :class:`~pyapprox.polynomials.univariate.globalpoly.orthopoly_base.OrthonormalPolynomial1D`.

The integrators return Python floats, so these polynomials are not
differentiable with respect to the measure. For discrete measures use
:class:`~pyapprox.polynomials.univariate.globalpoly.numeric.DiscreteNumericOrthonormalPolynomial1D`.
"""

from __future__ import annotations

import math
from typing import (
    Callable,
    Dict,
    Generic,
    List,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    evaluate_orthonormal_polynomial_1d,
)
from pyapprox.polynomials.univariate.transforms import (
    Univariate1DTransformProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class ContinuousMeasureProtocol(Protocol, Generic[Array]):
    """The density information a numeric orthonormal polynomial reads.

    Any continuous probability marginal satisfies it structurally.
    """

    def pdf(self, samples: Array) -> Array:
        """Evaluate the density at ``samples`` (1, nsamples).

        Returns an array of shape (1, nsamples).
        """
        ...

    def is_bounded(self) -> bool:
        """Return True if the support is a finite interval."""
        ...

    def interval(self, alpha: float) -> Array:
        """Return the central interval holding probability ``alpha``.

        Returns an array of shape (1, 2): [lower, upper]. ``alpha = 1``
        gives the support, with infinite ends where it is unbounded.
        """
        ...


@runtime_checkable
class IntegratorProtocol(Protocol, Generic[Array]):
    """A stateless integrator of a function over an interval."""

    def integrate(
        self, integrand: Callable[[Array], Array], lower: float, upper: float
    ) -> float:
        """Return the integral of ``integrand`` over [lower, upper].

        ``integrand`` maps samples of shape (1, nsamples) to values of
        shape (nsamples,). Either bound may be infinite if the
        integrator supports it.

        Raises
        ------
        NonConvergentIntegralError
            If the integral cannot be computed to the integrator's
            tolerance, for example because it diverges.
        """
        ...


class NonConvergentIntegralError(ValueError):
    """An integral did not converge to the integrator's tolerance."""


class _LegendreRules(Generic[Array]):
    """Gauss-Legendre rules on [-1, 1] with weights summing to 2.

    Rules are computed on first use and kept; the cache never changes
    the value returned.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self._legendre = LegendrePolynomial1D(bkd)
        self._rules: Dict[int, Tuple[Array, Array]] = {}

    def rule(self, npoints: int) -> Tuple[Array, Array]:
        """Return points (1, npoints) and weights (npoints,)."""
        if npoints not in self._rules:
            if self._legendre.nterms() < npoints:
                self._legendre.set_nterms(npoints)
            points, weights = self._legendre.gauss_quadrature_rule(npoints)
            self._rules[npoints] = (points, 2.0 * weights[:, 0])
        return self._rules[npoints]

    def integrate(
        self,
        integrand: Callable[[Array], Array],
        lower: float,
        upper: float,
        npoints: int,
    ) -> float:
        """Integrate over the finite interval [lower, upper]."""
        points, weights = self.rule(npoints)
        half_width = (upper - lower) / 2.0
        mapped = half_width * points + (lower + upper) / 2.0
        return self._bkd.to_float(
            half_width * self._bkd.sum(weights * integrand(mapped))
        )


class GaussLegendreIntegrator(Generic[Array]):
    """Gauss-Legendre quadrature on finite intervals.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    npoints : int
        Number of quadrature points. Default: 100.
    """

    def __init__(self, bkd: Backend[Array], npoints: int = 100) -> None:
        if npoints < 1:
            raise ValueError(f"npoints must be >= 1, got {npoints}")
        self._npoints = npoints
        self._rules = _LegendreRules(bkd)

    def integrate(
        self, integrand: Callable[[Array], Array], lower: float, upper: float
    ) -> float:
        """Return the integral over the finite interval [lower, upper]."""
        if not (math.isfinite(lower) and math.isfinite(upper)):
            raise ValueError(
                f"GaussLegendreIntegrator needs finite bounds, got "
                f"[{lower}, {upper}]; use UnboundedIntegrator"
            )
        return self._rules.integrate(integrand, lower, upper, self._npoints)


class UnboundedIntegrator(Generic[Array]):
    """Integrator for intervals with one or two infinite ends.

    Integrates a core interval of width ``interval_size`` at the finite
    end (or centered on 0 when both ends are infinite), then marches
    outward over intervals that double in width, so a slowly decaying
    tail is reached in logarithmically many steps. A tail stops when two
    consecutive pieces are both below ``rtol * |total| + atol``. Each
    piece is refined by doubling its Gauss-Legendre points until two
    estimates agree to the same tolerance. The integrand should decay
    in the tails; an integral that does not converge raises rather than
    returning a partial sum.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    npoints : int
        Initial Gauss-Legendre points per piece. Default: 50.
    interval_size : float
        Width of the core interval and of the first tail piece.
        Default: 2.0.
    atol, rtol : float
        Absolute and relative tolerances. Default: 1e-8 each.
    maxiters : int
        Maximum tail pieces per direction. Default: 60.
    maxinner_iters : int
        Maximum point doublings per piece. Default: 6.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        npoints: int = 50,
        interval_size: float = 2.0,
        atol: float = 1e-8,
        rtol: float = 1e-8,
        maxiters: int = 60,
        maxinner_iters: int = 6,
    ) -> None:
        if interval_size <= 0:
            raise ValueError(f"interval_size must be > 0, got {interval_size}")
        self._npoints = npoints
        self._interval_size = interval_size
        self._atol = atol
        self._rtol = rtol
        self._maxiters = maxiters
        self._maxinner_iters = maxinner_iters
        self._rules = _LegendreRules(bkd)

    def _converged(self, change: float, reference: float) -> bool:
        return abs(change) <= self._rtol * abs(reference) + self._atol

    def _piece(
        self, integrand: Callable[[Array], Array], lower: float, upper: float
    ) -> float:
        """Integrate one finite piece, doubling points until stable."""
        npoints = self._npoints
        value = self._rules.integrate(integrand, lower, upper, npoints)
        for _ in range(self._maxinner_iters):
            npoints *= 2
            refined = self._rules.integrate(integrand, lower, upper, npoints)
            if self._converged(refined - value, refined):
                return refined
            value = refined
        raise NonConvergentIntegralError(
            f"the integral over [{lower}, {upper}] did not settle after "
            f"{npoints} points"
        )

    def _tail(
        self,
        integrand: Callable[[Array], Array],
        start: float,
        direction: float,
        reference: float,
    ) -> float:
        """Integrate from ``start`` to infinity in ``direction`` (+1/-1)."""
        total = 0.0
        width = self._interval_size
        previous = math.inf
        for _ in range(self._maxiters):
            end = start + direction * width
            piece = self._piece(integrand, min(start, end), max(start, end))
            if not math.isfinite(piece):
                break
            total += piece
            scale = reference + total
            if self._converged(piece, scale) and self._converged(previous, scale):
                return total
            previous = piece
            start = end
            width *= 2.0
        raise NonConvergentIntegralError(
            f"the tail beyond {start} did not converge; the integrand may "
            "decay too slowly for the integral to exist"
        )

    def integrate(
        self, integrand: Callable[[Array], Array], lower: float, upper: float
    ) -> float:
        """Return the integral over [lower, upper], an end infinite."""
        lower_finite, upper_finite = math.isfinite(lower), math.isfinite(upper)
        if lower_finite and upper_finite:
            raise ValueError(
                "UnboundedIntegrator needs an infinite bound; use "
                "GaussLegendreIntegrator for finite intervals"
            )
        if lower_finite:
            core = (lower, lower + self._interval_size)
        elif upper_finite:
            core = (upper - self._interval_size, upper)
        else:
            core = (-self._interval_size / 2.0, self._interval_size / 2.0)
        total = self._piece(integrand, core[0], core[1])
        if not upper_finite:
            total += self._tail(integrand, core[1], 1.0, total)
        if not lower_finite:
            total += self._tail(integrand, core[0], -1.0, total)
        return total


class AffineImageMeasure(Generic[Array]):
    """The image of a measure under an affine transform.

    For a measure with density ``p`` on the user domain and a transform
    ``t = T(x)``, the image has density ``p(T^{-1}(t)) / |T'|`` and its
    intervals are the transform's image of the measure's. The transform
    must be increasing.

    Parameters
    ----------
    measure : ContinuousMeasureProtocol[Array]
        The measure on the user domain.
    transform : Univariate1DTransformProtocol[Array]
        Affine map from the user domain to the canonical one.
    """

    def __init__(
        self,
        measure: ContinuousMeasureProtocol[Array],
        transform: Univariate1DTransformProtocol[Array],
    ) -> None:
        _check_measure(measure)
        if not isinstance(transform, Univariate1DTransformProtocol):
            raise TypeError(
                "transform must satisfy Univariate1DTransformProtocol, got "
                f"{type(transform).__name__}"
            )
        self._measure = measure
        self._transform = transform

    def measure(self) -> ContinuousMeasureProtocol[Array]:
        """Return the measure on the user domain."""
        return self._measure

    def transform(self) -> Univariate1DTransformProtocol[Array]:
        """Return the transform onto the canonical domain."""
        return self._transform

    def pdf(self, samples: Array) -> Array:
        """Evaluate the image density at canonical ``samples`` (1, n)."""
        user = self._transform.map_from_canonical(samples)
        return self._measure.pdf(user) / abs(self._transform.jacobian_factor())

    def is_bounded(self) -> bool:
        """Return True if the support is a finite interval."""
        return self._measure.is_bounded()

    def interval(self, alpha: float) -> Array:
        """Return the canonical image of the central ``alpha`` interval."""
        return self._transform.map_to_canonical(self._measure.interval(alpha))

    def __repr__(self) -> str:
        return (
            f"AffineImageMeasure({type(self._measure).__name__}, "
            f"{type(self._transform).__name__})"
        )


def _support(
    measure: ContinuousMeasureProtocol[Array], bkd: Backend[Array]
) -> Tuple[float, float]:
    """The measure's support as floats, infinite ends included."""
    support = measure.interval(1.0)
    return bkd.to_float(support[0, 0]), bkd.to_float(support[0, 1])


def extend_predictor_corrector(
    ab: Optional[Array],
    nterms: int,
    measure: ContinuousMeasureProtocol[Array],
    integrator: IntegratorProtocol[Array],
    bkd: Backend[Array],
) -> Array:
    """Extend recursion coefficients by the predictor-corrector method.

    Step ``n`` predicts ``a_{n-1} = a_{n-2}`` and ``b_n = b_{n-1}``, then
    corrects ``a_{n-1}`` by the integral of ``p_n p_{n-1}`` and ``b_n``
    by that of ``p_n^2`` against the density (Gautschi, "Orthogonal
    Polynomials: Computation and Approximation", 2004). Rows held in
    ``ab`` are final, so extending ``m`` rows to ``n`` costs two
    integrals per new row and gives the rows computing ``n`` at once
    would.

    Parameters
    ----------
    ab : Array or None
        Rows already computed, shape (m, 2), or None.
    nterms : int
        Number of rows to return.
    measure : ContinuousMeasureProtocol[Array]
        The measure on the polynomial's domain; its support,
        ``interval(1.0)``, is the integration domain.
    integrator : IntegratorProtocol[Array]
        Integrates over the support.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        Shape (nterms, 2). Not differentiable with respect to the
        measure.

    Raises
    ------
    ValueError
        If a row cannot be computed, for example because the measure has
        too few finite moments for ``nterms`` rows.
    """
    nheld = 0 if ab is None else ab.shape[0]
    if ab is not None and nterms <= nheld:
        return ab[:nterms]
    if nterms <= 0:
        return bkd.zeros((0, 2))
    lower, upper = _support(measure, bkd)
    a: List[float] = []
    b: List[float] = []
    if ab is not None:
        a = [bkd.to_float(value) for value in ab[:, 0]]
        b = [bkd.to_float(value) for value in ab[:, 1]]

    def density(samples: Array) -> Array:
        return measure.pdf(samples)[0]

    def integrate(integrand: Callable[[Array], Array], row: int) -> float:
        try:
            return integrator.integrate(integrand, lower, upper)
        except NonConvergentIntegralError as err:
            raise ValueError(
                f"row {row} of the recurrence could not be computed: {err}. "
                f"The measure may have too few finite moments for {nterms} "
                "terms."
            ) from err

    def rows(rows_a: List[float], rows_b: List[float]) -> Array:
        return bkd.stack([bkd.asarray(rows_a), bkd.asarray(rows_b)], axis=1)

    if not b:
        b.append(math.sqrt(integrate(density, 0)))
    # The integrands below are called within their iteration, so reading
    # the loop variables from the enclosing scope is safe.
    for idx in range(max(len(a), 1), nterms + 1):
        b_pred = b[idx - 1]
        if len(a) < idx:
            # Predict a_{idx-1}, then correct it with <p_idx, p_{idx-1}>
            a_pred = a[idx - 2] if idx > 1 else 0.0
            predicted = rows(a + [a_pred, 0.0], b + [b_pred])

            def cross(samples: Array) -> Array:
                vals = evaluate_orthonormal_polynomial_1d(predicted, bkd, samples)
                return density(samples) * vals[:, idx] * vals[:, idx - 1]

            a.append(a_pred + b[idx - 1] * integrate(cross, idx - 1))
        if idx == nterms:
            break
        # Correct b_idx with <p_idx, p_idx>, using the corrected a_{idx-1}
        corrected = rows(a + [0.0], b + [b_pred])

        def square(samples: Array) -> Array:
            vals = evaluate_orthonormal_polynomial_1d(corrected, bkd, samples)
            return density(samples) * vals[:, idx] ** 2

        norm_sq = integrate(square, idx)
        if not norm_sq > 0.0:
            raise ValueError(
                f"row {idx} of the recurrence has squared norm {norm_sq}; "
                f"the measure may not support {nterms} orthogonal polynomials"
            )
        b.append(b_pred * math.sqrt(norm_sq))
    return bkd.stack([bkd.asarray(a[:nterms]), bkd.asarray(b[:nterms])], axis=1)


class PredictorCorrectorRecurrence(Generic[Array]):
    """Recurrence of a continuous measure by the predictor-corrector method.

    See :func:`extend_predictor_corrector`. Holds only its measure,
    integrator and backend.

    Parameters
    ----------
    measure : ContinuousMeasureProtocol[Array]
        The measure on the polynomial's domain.
    integrator : IntegratorProtocol[Array]
        Integrates over the measure's support.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(
        self,
        measure: ContinuousMeasureProtocol[Array],
        integrator: IntegratorProtocol[Array],
        bkd: Backend[Array],
    ) -> None:
        _check_measure(measure)
        if not isinstance(integrator, IntegratorProtocol):
            raise TypeError(
                "integrator must satisfy IntegratorProtocol (integrate), got "
                f"{type(integrator).__name__}"
            )
        self._measure = measure
        self._integrator = integrator
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def measure(self) -> ContinuousMeasureProtocol[Array]:
        """Return the measure."""
        return self._measure

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_predictor_corrector(
            ab, nterms, self._measure, self._integrator, self._bkd
        )

    def max_nterms(self) -> None:
        """Return None: a continuous measure has infinitely many support points."""
        return None

    def __repr__(self) -> str:
        return (
            f"PredictorCorrectorRecurrence({self._measure!r}, "
            f"{type(self._integrator).__name__})"
        )


def _check_measure(marginal: object) -> None:
    """Raise TypeError unless ``marginal`` satisfies the measure protocol."""
    if not isinstance(marginal, ContinuousMeasureProtocol):
        raise TypeError(
            "marginal must satisfy ContinuousMeasureProtocol (pdf, "
            f"is_bounded, interval), got {type(marginal).__name__}"
        )


class ContinuousNumericOrthonormalPolynomial1D(
    OrthonormalPolynomial1D[Array], Generic[Array]
):
    """Orthonormal polynomials of a continuous measure, computed numerically.

    The polynomials live on the measure's own domain; nothing is mapped.
    For a marginal, pass its canonical image,
    ``AffineImageMeasure(marginal, transform)``, and map samples with
    the same ``transform`` (``polynomial_for_marginal`` in
    ``pyapprox.surrogates.pairing.marginal_bases`` does both).

    Parameters
    ----------
    measure : ContinuousMeasureProtocol[Array]
        The measure on the polynomial's domain.
    bkd : Backend[Array]
        Computational backend.
    nquad_points : int
        Quadrature points of the default integrator. Default: 100.
    integrator : IntegratorProtocol[Array], optional
        The integrator. Default: ``GaussLegendreIntegrator`` for a
        bounded measure, ``UnboundedIntegrator`` otherwise, chosen once
        here.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.probability.univariate import BetaMarginal
    >>> from pyapprox.polynomials.univariate.transforms import (
    ...     BoundedAffineTransform1D,
    ... )
    >>> bkd = NumpyBkd()
    >>> measure = AffineImageMeasure(
    ...     BetaMarginal(3.0, 2.0, bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
    ... )
    >>> poly = ContinuousNumericOrthonormalPolynomial1D(measure, bkd)
    >>> poly.set_nterms(5)
    >>> values = poly(bkd.array([[-0.6, 0.0, 0.6]]))  # Shape: (3, 5)
    """

    def __init__(
        self,
        measure: ContinuousMeasureProtocol[Array],
        bkd: Backend[Array],
        nquad_points: int = 100,
        integrator: Optional[IntegratorProtocol[Array]] = None,
    ) -> None:
        _check_measure(measure)
        if integrator is None:
            if measure.is_bounded():
                integrator = GaussLegendreIntegrator(bkd, nquad_points)
            else:
                integrator = UnboundedIntegrator(bkd, npoints=nquad_points)
        super().__init__(PredictorCorrectorRecurrence(measure, integrator, bkd))
