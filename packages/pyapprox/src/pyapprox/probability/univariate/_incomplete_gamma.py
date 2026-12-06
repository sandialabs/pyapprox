"""The regularized lower incomplete gamma function in backend operations.

``P(k, x) = γ(k, x) / Γ(k)``, the CDF of a unit-rate Gamma(k), computed
with backend operations only, so every derivative of every order in
``k`` and ``x`` comes from automatic differentiation through it. SciPy
has no derivative in ``k``, which is why this exists.

Two methods, chosen per element:

- for ``x < k + 1`` the series
  ``P = x^k e^(-x) / Γ(k + 1) Σ_n x^n / ((k + 1) ... (k + n))``;
- otherwise the continued fraction for ``Q = 1 - P``, evaluated by the
  modified Lentz method.

Both run on every element, with inputs replaced by harmless ones where
the element uses the other method (a discarded ``where`` branch still
sends its NaN into the gradient), for a fixed number of iterations and
with no early exit, so nothing waits on the device and the function
can be traced by ``jit``. The number of iterations sets the largest
shape computed to full accuracy: the slowest point is ``x ≈ k``, where
both methods need about ``10 √k`` iterations
(:func:`iterations_for_max_shape`).

The inverses, :func:`inverse_regularized_lower_gamma` and
:func:`inverse_regularized_upper_gamma`, take SciPy's value as a
constant and attach the exact derivatives with one Halley step on this
module's ``P``.
"""

import math
from typing import Tuple

import scipy.special

from pyapprox.util.backends.protocols import Array, Backend

# The Stirling series lgamma(k) - ((k - 1/2) log k - k + log(2 pi) / 2)
# = sum_j _STIRLING[j] / k^(2 j + 1), accurate to rounding for k >= 10.
_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
    -3617.0 / 122400.0,
)
# Below this shape the plain log-prefactor has no large terms to cancel.
STIRLING_FROM = 10.0


def stirling_correction(k: Array, bkd: Backend[Array]) -> Array:
    """``lgamma(k) - ((k - 1/2) log k - k + log(2π)/2)`` for
    ``k >= STIRLING_FROM``, from its series, accurate to rounding there.
    Small where ``lgamma`` is large, so differences of ``lgamma`` at
    large arguments can be formed without cancelling large terms."""
    inv_k2 = 1.0 / (k * k)
    correction = bkd.zeros_like(k)
    for coefficient in reversed(_STIRLING):
        correction = correction * inv_k2 + coefficient
    return correction / k


def iterations_for_max_shape(max_shape: float) -> int:
    """Iterations that compute ``P(k, x)`` to full accuracy for every
    ``k <= max_shape`` and every ``x``.

    The slowest point is ``x ≈ k``, where the series and the continued
    fraction need about ``10 √k`` iterations (35 at k = 8, 97 at 100,
    278 at 1000, measured); small shapes need at most 45. The margin of
    48 covers both.
    """
    if not max_shape > 0.0:
        raise ValueError(f"max_shape must be positive, got {max_shape}")
    return math.ceil(10.0 * math.sqrt(max_shape)) + 48


def _log_prefactor(shape: Array, x: Array, bkd: Backend[Array]) -> Array:
    """``log(x^k e^(-x) / Γ(k))`` for ``x > 0``.

    For large ``k`` the terms of ``k log x - x - lgamma(k)`` are of size
    ``k log k`` and cancel to a few units, so their rounding becomes the
    error of ``P``. With ``s = x/k - 1`` the same quantity is
    ``-k (s - log(x/k)) + log(k)/2 - log(2π)/2 - c(k)``, ``c`` the
    Stirling series, in which nothing large cancels. It is used for
    ``k >= 10``.
    """
    plain = shape * bkd.log(x) - x - bkd.gammaln(shape)
    large = shape >= STIRLING_FROM
    # A shape the large-k form can take, wherever the element uses plain.
    k = bkd.where(large, shape, STIRLING_FROM)
    correction = stirling_correction(k, bkd)
    ratio = x / k
    s = ratio - 1.0
    # log(x/k): log1p(s) is exact near s = 0, where log(ratio) would lose
    # the small difference; far from it, forming s first loses ratio
    # itself (s = -1 + 2e-5 keeps ratio only to eps / 2e-5), so log there.
    near = bkd.abs(s) < 0.5
    # log1p sees 0 where unused: s rounds to -1 at a tiny x, and log1p(-1)
    # = -inf would send NaN into the gradient through the discarded branch.
    log_ratio = bkd.where(near, bkd.log1p(bkd.where(near, s, 0.0)), bkd.log(ratio))
    stable = (
        -k * (s - log_ratio)
        + 0.5 * bkd.log(k)
        - 0.5 * math.log(2.0 * math.pi)
        - correction
    )
    return bkd.where(large, stable, plain)


def regularized_lower_gamma(
    shape: Array, x: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``P(k, x)``, the regularized lower incomplete gamma function.

    Parameters
    ----------
    shape : Array
        ``k > 0``, broadcastable against ``x``.
    x : Array
        ``x > 0``; the caller handles ``x <= 0``, where ``P = 0``.
    bkd : Backend[Array]
        Backend for the computation.
    niterations : int
        Iterations of the series and of the continued fraction; from
        :func:`iterations_for_max_shape` for the largest shape needed.

    Returns
    -------
    Array
        ``P(k, x)``, the broadcast shape of ``shape`` and ``x``.
    """
    return _regularized_gamma_pair(shape, x, bkd, niterations)[0]


def regularized_upper_gamma(
    shape: Array, x: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``Q(k, x) = 1 - P(k, x)``, to full relative accuracy where ``P``
    rounds to 1: the survival function of a unit-rate Gamma(k).

    Arguments and result as for :func:`regularized_lower_gamma`.
    """
    return _regularized_gamma_pair(shape, x, bkd, niterations)[1]


def inverse_regularized_lower_gamma(
    shape: Array, probs: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``x`` with ``P(k, x) = p``: the quantile of the unit-rate Gamma(k).

    The value is SciPy's ``gammaincinv``, computed on the host as a
    constant (``bkd.host_call``), moved by one Halley step on
    ``F(x) = P(k, x) - p`` in backend operations with ``k`` and ``p``
    live. The step moves the value only by the difference between
    SciPy's root and this module's (rounding-sized), and gives the exact
    implicit-function derivatives: ``dx/dp = 1/f``, ``dx/dk = -P_k/f``,
    and the second derivatives too (a Newton step alone loses
    ``-f_x P_k^2 / f^3``; the Halley step's ``u^2`` term restores it).
    Third derivatives are not exact. Above ``p = 1/2`` the residual is
    formed from the upper tail, ``(1 - p) - Q(k, x)``, which keeps its
    digits where ``P`` rounds to 1.

    Parameters
    ----------
    shape : Array
        ``k > 0``, broadcastable against ``probs``.
    probs : Array
        ``0 <= p <= 1``; ``p = 0`` gives 0 and ``p = 1`` gives ``inf``,
        with zero derivatives.
    bkd : Backend[Array]
        Backend for the computation.
    niterations : int
        As for :func:`regularized_lower_gamma`.

    Returns
    -------
    Array
        The quantiles, the broadcast shape of ``shape`` and ``probs``.
    """
    at_zero = probs <= 0.0
    at_one = probs >= 1.0
    # A probability with a finite, positive quantile at the ends, whose
    # results are replaced, so their discarded branch stays finite.
    safe_probs = bkd.where(at_zero | at_one, 0.5, probs)
    host = bkd.host_call(scipy.special.gammaincinv, shape, safe_probs)
    # SciPy's root underflows to 0 deep in the lower tail of a small
    # shape, and overflows to inf in the upper tail.
    collapsed_low = host <= 0.0
    collapsed_high = bkd.isinf(host)
    x = bkd.where(collapsed_low | collapsed_high, 1.0, host)

    lower, upper = _regularized_gamma_pair(shape, x, bkd, niterations)
    residual = bkd.where(
        safe_probs > 0.5, (1.0 - safe_probs) - upper, lower - safe_probs
    )
    quantile = _halley_step(shape, x, residual, bkd)

    quantile = bkd.where(at_zero | collapsed_low, 0.0, quantile)
    return bkd.where(at_one | collapsed_high, math.inf, quantile)


def inverse_regularized_upper_gamma(
    shape: Array, survival: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``x`` with ``Q(k, x) = q``: the inverse survival function of the
    unit-rate Gamma(k).

    As :func:`inverse_regularized_lower_gamma`, from SciPy's
    ``gammainccinv``, with the residual ``P(k, x) - (1 - q)`` formed from
    the tail that holds its digits: ``q - Q(k, x)`` below ``q = 1/2``, so
    ``x`` keeps its relative accuracy where ``Q`` is far below
    ``eps``. ``dx/dq = -1/f``.

    Parameters
    ----------
    shape : Array
        ``k > 0``, broadcastable against ``survival``.
    survival : Array
        ``0 <= q <= 1``; ``q = 1`` gives 0 and ``q = 0`` gives ``inf``,
        with zero derivatives.
    bkd : Backend[Array]
        Backend for the computation.
    niterations : int
        As for :func:`regularized_lower_gamma`.

    Returns
    -------
    Array
        The points, the broadcast shape of ``shape`` and ``survival``.
    """
    at_zero = survival <= 0.0
    at_one = survival >= 1.0
    # A probability with a finite, positive root at the ends, whose
    # results are replaced, so their discarded branch stays finite.
    safe_survival = bkd.where(at_zero | at_one, 0.5, survival)
    host = bkd.host_call(scipy.special.gammainccinv, shape, safe_survival)
    collapsed_low = host <= 0.0
    collapsed_high = bkd.isinf(host)
    x = bkd.where(collapsed_low | collapsed_high, 1.0, host)

    lower, upper = _regularized_gamma_pair(shape, x, bkd, niterations)
    # P(k, x) - (1 - q); 1 - q is exact for q >= 1/2.
    residual = bkd.where(
        safe_survival < 0.5, safe_survival - upper, lower - (1.0 - safe_survival)
    )
    root = _halley_step(shape, x, residual, bkd)

    root = bkd.where(at_one | collapsed_low, 0.0, root)
    return bkd.where(at_zero | collapsed_high, math.inf, root)


def _halley_step(shape: Array, x: Array, residual: Array, bkd: Backend[Array]) -> Array:
    """One Halley step from ``x`` towards the root of ``P(k, x) - p``,
    given ``residual = P(k, x) - p`` however it was formed."""
    # log f(x) = log(x^k e^(-x) / Γ(k)) - log x, without cancellation
    log_density = _log_prefactor(shape, x, bkd) - bkd.log(x)
    step = residual * bkd.exp(-log_density)
    log_density_slope = (shape - 1.0) / x - 1.0
    return x - step - 0.5 * log_density_slope * step * step


def _regularized_gamma_pair(
    shape: Array, x: Array, bkd: Backend[Array], niterations: int
) -> Tuple[Array, Array]:
    """``(P(k, x), Q(k, x))``, each to full relative accuracy: the method
    an element uses computes one of them directly."""
    series = x < shape + 1.0

    # Series, at a point where it converges fast wherever it is unused.
    xs = bkd.where(series, x, 0.5 * shape)
    term = bkd.ones_like(xs)
    total = bkd.ones_like(xs)
    for n in range(1, niterations + 1):
        term = term * xs / (shape + float(n))
        total = total + term
    p_series = bkd.exp(_log_prefactor(shape, xs, bkd) - bkd.log(shape)) * total

    # Continued fraction for Q (modified Lentz), at a point where it
    # converges fast wherever it is unused. b_0 = x + 1 - k >= 2 there.
    xc = bkd.where(series, 2.0 * shape + 2.0, x)
    floor = bkd.eps() ** 2
    b = xc + 1.0 - shape
    c = bkd.full_like(b, 1.0 / floor)
    d = 1.0 / b
    h = d
    for i in range(1, niterations + 1):
        a = -float(i) * (float(i) - shape)
        b = b + 2.0
        d = a * d + b
        d = bkd.where(bkd.abs(d) < floor, floor, d)
        c = b + a / c
        c = bkd.where(bkd.abs(c) < floor, floor, c)
        d = 1.0 / d
        h = h * d * c
    q_fraction = bkd.exp(_log_prefactor(shape, xc, bkd)) * h

    return (
        bkd.where(series, p_series, 1.0 - q_fraction),
        bkd.where(series, 1.0 - p_series, q_fraction),
    )
