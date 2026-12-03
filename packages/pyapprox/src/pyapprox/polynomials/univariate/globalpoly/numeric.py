"""Numeric orthonormal polynomials for discrete measures.

The recursion coefficients of a discrete measure (weighted samples) are
computed by the Stieltjes procedure, which extends rows already held:
- extend_stieltjes / StieltjesRecurrence: the procedure and its recurrence
- LatticeStieltjesRecurrence: the procedure on an infinite integer
  support, truncated where the rows requested settle
- stieltjes_recursion: all rows from scratch
- DiscreteNumericOrthonormalPolynomial1D: the polynomial of weighted samples
"""

import math
from typing import Generic, List, Optional, Protocol, Tuple, runtime_checkable

from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    evaluate_orthonormal_polynomial_1d,
)
from pyapprox.util.backends.protocols import Array, Backend


def extend_stieltjes(
    ab: Optional[Array],
    nterms: int,
    samples: Array,
    weights: Array,
    bkd: Backend[Array],
    ortho_tol: float = 1e-10,
) -> Array:
    """Extend recursion coefficients of a discrete measure (Stieltjes).

    Row ``n`` holds ``a_n = <x p_n, p_n>`` and ``b_n``, the norm of the
    unnormalized ``p_n``, with inner products ``<f, g> = sum_k w_k f(x_k)
    g(x_k)``. The last two polynomials are rebuilt at the samples from
    the rows held, so no state is kept between calls and only the new
    rows are computed.

    Parameters
    ----------
    ab : Array or None
        Rows already computed, shape (m, 2), or None.
    nterms : int
        Number of rows to return (at most the number of samples).
    samples : Array
        Sample points. Shape: (nsamples,)
    weights : Array
        Sample weights, normalized here to sum to 1. Shape: (nsamples,)
    bkd : Backend[Array]
        Computational backend.
    ortho_tol : float
        Smallest squared norm accepted for a new polynomial. Default 1e-10.

    Returns
    -------
    Array
        Shape (nterms, 2).

    Raises
    ------
    ValueError
        If ``nterms`` exceeds the number of samples, or a new polynomial's
        squared norm falls below ``ortho_tol`` (breakdown).
    """
    nsamples = samples.shape[0]
    if nterms > nsamples:
        raise ValueError(f"Cannot compute {nterms} terms from {nsamples} samples")
    nheld = 0 if ab is None else ab.shape[0]
    if ab is not None and nterms <= nheld:
        return ab[:nterms]
    if nterms <= 0:
        return bkd.zeros((0, 2))
    weights = weights / bkd.sum(weights)

    a_list: List[Array] = []
    b_list: List[Array] = []
    if ab is None:
        # p_{-1} = 0, p_0 = 1 (normalized); b_0 = 1 (probability measure)
        p_prev = bkd.zeros_like(samples)
        p_curr = bkd.ones_like(samples)
        b_list.append(bkd.ones((), dtype=samples.dtype))
        a_list.append(bkd.sum(weights * samples * p_curr * p_curr))
    else:
        a_list = [ab[ii, 0] for ii in range(nheld)]
        b_list = [ab[ii, 1] for ii in range(nheld)]
        vals = evaluate_orthonormal_polynomial_1d(ab, bkd, samples[None, :])
        p_curr = vals[:, nheld - 1]
        p_prev = vals[:, nheld - 2] if nheld > 1 else bkd.zeros_like(samples)

    while len(a_list) < nterms:
        last = len(a_list) - 1
        # Unnormalized p_{last+1}
        p_next = (samples - a_list[last]) * p_curr
        if last > 0:
            p_next = p_next - b_list[last] * p_prev
        norm_sq = bkd.sum(weights * p_next * p_next)
        if bkd.to_bool(norm_sq < ortho_tol):
            raise ValueError(
                f"Stieltjes breakdown at term {last + 1}: norm^2 = "
                f"{bkd.to_float(norm_sq)}"
            )
        b_list.append(bkd.sqrt(norm_sq))
        p_prev = p_curr
        p_curr = p_next / b_list[-1]
        a_list.append(bkd.sum(weights * samples * p_curr * p_curr))

    return bkd.stack([bkd.stack(a_list), bkd.stack(b_list)], axis=1)


def stieltjes_recursion(
    samples: Array,
    weights: Array,
    nterms: int,
    bkd: Backend[Array],
    ortho_tol: float = 1e-10,
) -> Array:
    """Compute ``nterms`` recursion coefficients of a discrete measure.

    ``extend_stieltjes`` from no rows; see it for the parameters.
    """
    return extend_stieltjes(None, nterms, samples, weights, bkd, ortho_tol)


class StieltjesRecurrence(Generic[Array]):
    """Recurrence of a discrete measure by the Stieltjes procedure.

    See :func:`extend_stieltjes`. Holds only its samples, normalized
    weights, tolerance and backend.

    Parameters
    ----------
    samples : Array
        Sample points. Shape: (nsamples,)
    weights : Array
        Sample weights, normalized to sum to 1. Shape: (nsamples,)
    bkd : Backend[Array]
        Computational backend.
    ortho_tol : float
        Smallest squared norm accepted for a new polynomial. Default 1e-10.
    """

    def __init__(
        self,
        samples: Array,
        weights: Array,
        bkd: Backend[Array],
        ortho_tol: float = 1e-10,
    ) -> None:
        if samples.ndim != 1 or weights.shape != samples.shape:
            raise ValueError(
                "samples and weights must be 1D of equal length, got "
                f"{tuple(samples.shape)} and {tuple(weights.shape)}"
            )
        self._samples = samples
        self._weights = weights / bkd.sum(weights)
        self._bkd = bkd
        self._ortho_tol = ortho_tol

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def samples(self) -> Array:
        """Return the sample points."""
        return self._samples

    def weights(self) -> Array:
        """Return the normalized weights."""
        return self._weights

    def max_nterms(self) -> int:
        """Return the number of samples, the size of the support."""
        return int(self._samples.shape[0])

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_stieltjes(
            ab, nterms, self._samples, self._weights, self._bkd, self._ortho_tol
        )

    def __repr__(self) -> str:
        return f"StieltjesRecurrence(nsamples={self._samples.shape[0]})"


class NonConvergentRecurrenceError(ValueError):
    """Recursion coefficients did not settle as the support grew."""


@runtime_checkable
class DiscreteLatticeMeasureProtocol(Protocol, Generic[Array]):
    """A discrete measure on a run of consecutive integers.

    What :class:`LatticeStieltjesRecurrence` reads; every SciPy discrete
    distribution satisfies it structurally.
    """

    def pmf(self, samples: Array) -> Array:
        """Evaluate the masses at integer ``samples`` (1, nsamples).

        Returns an array of shape (1, nsamples).
        """
        ...

    def interval(self, alpha: float) -> Array:
        """Return the central interval holding probability ``alpha``.

        Returns an array of shape (1, 2): [lower, upper]. ``alpha = 1``
        gives the support, with infinite ends where it is unbounded.
        """
        ...


class LatticeStieltjesRecurrence(Generic[Array]):
    """Recurrence of an integer measure with infinite support (Stieltjes).

    The rows are computed by :func:`extend_stieltjes` on a window of the
    support. Row ``n`` reads moments up to degree about ``2 n``, which
    the tail dominates, so no fixed cut serves every number of rows:
    the window's infinite ends grow, doubling each time, until two
    consecutive growths change the new rows by at most
    ``rtol * |row| + atol``. Rows already held are kept and only the new
    ones are checked.

    The masses come from ``measure.pmf`` as given, so the rows are not
    differentiable in the measure's parameters.

    Parameters
    ----------
    measure : DiscreteLatticeMeasureProtocol[Array]
        Masses on a run of consecutive integers with at least one
        infinite end.
    bkd : Backend[Array]
        Computational backend.
    rtol, atol : float
        Tolerances on the change of the new rows. Default 1e-12, 1e-14.
    maxiters : int
        Most window growths before giving up. Default 20.

    Raises
    ------
    ValueError
        If the measure's support is finite; use
        :class:`StieltjesRecurrence` on its masses.
    """

    def __init__(
        self,
        measure: DiscreteLatticeMeasureProtocol[Array],
        bkd: Backend[Array],
        rtol: float = 1e-12,
        atol: float = 1e-14,
        maxiters: int = 20,
    ) -> None:
        if not isinstance(measure, DiscreteLatticeMeasureProtocol):
            raise TypeError(
                "measure must satisfy DiscreteLatticeMeasureProtocol (pmf, "
                f"interval), got {type(measure).__name__}"
            )
        support = measure.interval(1.0)
        lower, upper = bkd.to_float(support[0, 0]), bkd.to_float(support[0, 1])
        if math.isfinite(lower) and math.isfinite(upper):
            raise ValueError(
                f"support [{lower}, {upper}] is finite; use StieltjesRecurrence "
                "on the measure's masses"
            )
        core = measure.interval(0.99)
        self._measure = measure
        self._bkd = bkd
        self._rtol = rtol
        self._atol = atol
        self._maxiters = maxiters
        self._lower = lower
        self._upper = upper
        self._core = (
            math.floor(bkd.to_float(core[0, 0])),
            math.ceil(bkd.to_float(core[0, 1])),
        )

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def max_nterms(self) -> None:
        """Return None: the support has infinitely many points."""
        return None

    def _masses(self, left: float, right: float) -> Tuple[Array, Array]:
        """The support points in [left, right] with nonzero mass."""
        bkd = self._bkd
        points = bkd.arange(left, right + 1.0, dtype=bkd.real_dtype())
        masses = self._measure.pmf(points[None, :])[0]
        keep = bkd.where(masses > 0.0)[0]
        return points[keep], masses[keep]

    def _settled(self, rows: Array, previous: Array) -> bool:
        bkd = self._bkd
        bound = self._rtol * bkd.abs(rows) + self._atol
        return bkd.to_bool(bkd.all(bkd.abs(rows - previous) <= bound))

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks.

        Raises
        ------
        NonConvergentRecurrenceError
            If the new rows have not settled after ``maxiters`` growths:
            the moments they need do not exist, or the tail decays only
            algebraically, so the change shrinks like a power of the
            window and does not reach the tolerances in reach (Zipf).
        """
        nheld = 0 if ab is None else ab.shape[0]
        if ab is not None and nterms <= nheld:
            return ab[:nterms]
        left = self._lower if math.isfinite(self._lower) else self._core[0]
        right = self._upper if math.isfinite(self._upper) else self._core[1]
        # Enough points for nterms rows however the window sits
        width = float(max(right - left, nterms, 1))
        previous: Optional[Array] = None
        nsettled = 0
        for _ in range(self._maxiters):
            points, masses = self._masses(left, right)
            if points.shape[0] >= nterms:
                rows = extend_stieltjes(ab, nterms, points, masses, self._bkd)
                new = rows[nheld:]
                if previous is not None and self._settled(new, previous):
                    nsettled += 1
                    if nsettled == 2:
                        return rows
                else:
                    nsettled = 0
                previous = new
            if not math.isfinite(self._lower):
                left -= width
            if not math.isfinite(self._upper):
                right += width
            width *= 2.0
        raise NonConvergentRecurrenceError(
            f"rows {nheld} to {nterms - 1} did not settle as the support grew "
            f"to [{left}, {right}]; the measure may lack the moments they need"
        )

    def __repr__(self) -> str:
        return f"LatticeStieltjesRecurrence({self._measure!r})"


class DiscreteNumericOrthonormalPolynomial1D(
    OrthonormalPolynomial1D[Array], Generic[Array]
):
    """Orthonormal polynomials from discrete samples and weights.

    Uses the Stieltjes procedure (:class:`StieltjesRecurrence`) to
    compute recursion coefficients from arbitrary discrete probability
    measures.

    It lives on the samples' own domain, e.g. {0, 1, 2, ...} for Poisson
    masses.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    samples : Array
        Sample points defining the measure. Shape: (nsamples,)
    weights : Array
        Weights at sample points. Shape: (nsamples,)
    ortho_tol : float
        Tolerance for orthonormality. Default: 1e-10.

    Examples
    --------
    >>> import numpy as np
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> # Discrete uniform on {0, 1, 2, 3, 4}
    >>> samples = bkd.asarray([0.0, 1.0, 2.0, 3.0, 4.0])
    >>> weights = bkd.ones((5,)) / 5
    >>> poly = DiscreteNumericOrthonormalPolynomial1D(bkd, samples, weights)
    >>> poly.set_nterms(5)
    """

    def __init__(
        self,
        bkd: Backend[Array],
        samples: Array,
        weights: Array,
        ortho_tol: float = 1e-10,
    ) -> None:
        recurrence = StieltjesRecurrence(samples, weights, bkd, ortho_tol)
        self._samples = recurrence.samples()
        self._weights = recurrence.weights()
        super().__init__(recurrence)

    @property
    def samples(self) -> Array:
        """Return sample points."""
        return self._samples

    @property
    def weights(self) -> Array:
        """Return normalized weights."""
        return self._weights

    def check_orthonormality(self, tol: float = 1e-8) -> bool:
        """Check if polynomials are orthonormal with respect to measure.

        Parameters
        ----------
        tol : float
            Tolerance for orthonormality check.

        Returns
        -------
        bool
            True if orthonormal within tolerance.
        """
        # Evaluate polynomials at sample points
        samples_2d = self._bkd.reshape(self._samples, (1, -1))
        values = self(samples_2d)  # (nsamples, nterms)

        # Compute inner product matrix
        # <p_i, p_j> = sum_k w_k * p_i(x_k) * p_j(x_k)
        weighted_values = values * self._bkd.reshape(self._weights, (-1, 1))
        gram = self._bkd.dot(values.T, weighted_values)

        # Should be identity
        eye = self._bkd.eye(self.nterms())
        return self._bkd.allclose(gram, eye, atol=tol)

    def __repr__(self) -> str:
        return (
            f"DiscreteNumericOrthonormalPolynomial1D("
            f"nsamples={len(self._samples)}, nterms={self.nterms()})"
        )


class WeightedSamplePolynomial1D(
    DiscreteNumericOrthonormalPolynomial1D[Array], Generic[Array]
):
    """Convenience class for uniform weights.

    Creates polynomials orthogonal with respect to the empirical
    distribution of the provided samples (equal weights).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    samples : Array
        Sample points. Shape: (nsamples,)
    """

    def __init__(
        self,
        bkd: Backend[Array],
        samples: Array,
    ):
        nsamples = len(samples)
        weights = bkd.ones((nsamples,)) / nsamples
        super().__init__(bkd, samples, weights)

    def __repr__(self) -> str:
        return (
            f"WeightedSamplePolynomial1D("
            f"nsamples={len(self._samples)}, nterms={self.nterms()})"
        )
