"""The regularized incomplete beta function in backend operations.

``I_x(a, b)``, the CDF of a Beta(a, b) on ``[0, 1]``, computed with
backend operations only, so every derivative of every order in ``a``,
``b`` and ``x`` comes from automatic differentiation through it. SciPy
has no derivative in ``a`` or ``b``, which is why this exists.

The continued fraction for ``I_x(a, b)``, evaluated by the modified
Lentz method, converges fast for ``x < (a + 1) / (a + b + 2)``;
elsewhere ``I_x(a, b) = 1 - I_(1-x)(b, a)`` moves the point there. Each
element therefore runs one fraction, on swapped inputs where needed,
for a fixed number of iterations with no early exit, so nothing waits
on the device and the function can be traced by ``jit``. The number of
iterations sets the largest shapes computed to full accuracy
(:func:`iterations_for_max_shape`).

The inverses, :func:`inverse_regularized_incomplete_beta` and
:func:`inverse_regularized_incomplete_beta_complement`, take SciPy's
value as a constant and attach the exact derivatives with one Halley
step on this module's ``I``.
"""

import math
from typing import Tuple

import scipy.special

from pyapprox.probability.univariate._incomplete_gamma import (
    STIRLING_FROM,
    stirling_correction,
)
from pyapprox.util.backends.protocols import Array, Backend


def iterations_for_max_shape(max_shape: float) -> int:
    """Iterations that compute ``I_x(a, b)`` to full accuracy for every
    ``a, b <= max_shape`` and every ``x``.

    The fraction is slowest when one shape is small and the other large;
    measured worst over x: 26 iterations at max(a, b) = 10, 56 at 100,
    82 at 500, 78 at 1000 (two terms of the fraction per iteration).
    ``ceil(2.5 sqrt(max_shape)) + 48`` covers each of these (73 at 100,
    128 at 1000).
    """
    if not max_shape > 0.0:
        raise ValueError(f"max_shape must be positive, got {max_shape}")
    return math.ceil(2.5 * math.sqrt(max_shape)) + 48


def regularized_incomplete_beta(
    a: Array, b: Array, x: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``I_x(a, b)``, the regularized incomplete beta function.

    Parameters
    ----------
    a, b : Array
        Shapes ``a, b > 0``, broadcastable against ``x``.
    x : Array
        ``0 < x < 1``; the caller handles the ends, where ``I`` is 0 and 1.
    bkd : Backend[Array]
        Backend for the computation.
    niterations : int
        Iterations of the continued fraction; from
        :func:`iterations_for_max_shape` for the largest shape needed.

    Returns
    -------
    Array
        ``I_x(a, b)``, the broadcast shape of ``a``, ``b`` and ``x``.
    """
    return _regularized_incomplete_beta_pair(a, b, x, bkd, niterations)[0]


def regularized_incomplete_beta_complement(
    a: Array, b: Array, x: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``1 - I_x(a, b)``, to full relative accuracy where ``I`` rounds
    to 1: the survival function of a Beta(a, b) on ``[0, 1]``.

    Arguments and result as for :func:`regularized_incomplete_beta`.
    """
    return _regularized_incomplete_beta_pair(a, b, x, bkd, niterations)[1]


def inverse_regularized_incomplete_beta(
    a: Array, b: Array, probs: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``x`` with ``I_x(a, b) = p``: the quantile of the Beta(a, b) on
    ``[0, 1]``.

    The value is SciPy's ``betaincinv``, computed on the host as a
    constant (``bkd.host_call``), moved by one Halley step on
    ``F(x) = I_x(a, b) - p`` in backend operations with ``a``, ``b`` and
    ``p`` live. The step moves the value only by the difference between
    SciPy's root and this module's (rounding-sized), and gives the exact
    implicit-function derivatives, first and second (the ``u^2`` term of
    the Halley step supplies the second-order term a Newton step loses);
    third derivatives are not exact. Above ``p = 1/2`` the residual is
    formed from the upper tail, ``(1 - p) - (1 - I_x(a, b))``, which
    keeps its digits where ``I`` rounds to 1.

    Parameters
    ----------
    a, b : Array
        Shapes ``a, b > 0``, broadcastable against ``probs``.
    probs : Array
        ``0 <= p <= 1``; ``p = 0`` gives 0 and ``p = 1`` gives 1, with
        zero derivatives.
    bkd : Backend[Array]
        Backend for the computation.
    niterations : int
        As for :func:`regularized_incomplete_beta`.

    Returns
    -------
    Array
        The quantiles, the broadcast shape of ``a``, ``b`` and ``probs``.
    """
    at_zero = probs <= 0.0
    at_one = probs >= 1.0
    # A probability with an interior quantile at the ends, whose results
    # are replaced, so their discarded branch stays finite.
    safe_probs = bkd.where(at_zero | at_one, 0.5, probs)
    host = bkd.host_call(scipy.special.betaincinv, a, b, safe_probs)
    # SciPy's root rounds to an end deep in a tail.
    collapsed_low = host <= 0.0
    collapsed_high = host >= 1.0
    x = bkd.where(collapsed_low | collapsed_high, 0.5, host)

    lower, upper = _regularized_incomplete_beta_pair(a, b, x, bkd, niterations)
    residual = bkd.where(
        safe_probs > 0.5, (1.0 - safe_probs) - upper, lower - safe_probs
    )
    quantile = _halley_step(a, b, x, residual, bkd)

    quantile = bkd.where(at_zero | collapsed_low, 0.0, quantile)
    return bkd.where(at_one | collapsed_high, 1.0, quantile)


def inverse_regularized_incomplete_beta_complement(
    a: Array, b: Array, survival: Array, bkd: Backend[Array], niterations: int
) -> Array:
    """``x`` with ``1 - I_x(a, b) = q``: the inverse survival function of
    the Beta(a, b) on ``[0, 1]``.

    As :func:`inverse_regularized_incomplete_beta`, from SciPy's
    ``betainccinv``, with the residual ``I_x(a, b) - (1 - q)`` formed
    from the tail that holds its digits: ``q - (1 - I_x(a, b))`` below
    ``q = 1/2``. ``dx/dq = -1/f``. Near 1 the root is as accurate as a
    float near 1 can be: its distance to 1 holds only ``eps / (1 - x)``
    relative.

    Parameters
    ----------
    a, b : Array
        Shapes ``a, b > 0``, broadcastable against ``survival``.
    survival : Array
        ``0 <= q <= 1``; ``q = 1`` gives 0 and ``q = 0`` gives 1, with
        zero derivatives.
    bkd : Backend[Array]
        Backend for the computation.
    niterations : int
        As for :func:`regularized_incomplete_beta`.

    Returns
    -------
    Array
        The points, the broadcast shape of ``a``, ``b`` and ``survival``.
    """
    at_zero = survival <= 0.0
    at_one = survival >= 1.0
    # A probability with an interior root at the ends, whose results are
    # replaced, so their discarded branch stays finite.
    safe_survival = bkd.where(at_zero | at_one, 0.5, survival)
    host = bkd.host_call(scipy.special.betainccinv, a, b, safe_survival)
    collapsed_low = host <= 0.0
    collapsed_high = host >= 1.0
    x = bkd.where(collapsed_low | collapsed_high, 0.5, host)

    lower, upper = _regularized_incomplete_beta_pair(a, b, x, bkd, niterations)
    # I_x(a, b) - (1 - q); 1 - q is exact for q >= 1/2.
    residual = bkd.where(
        safe_survival < 0.5, safe_survival - upper, lower - (1.0 - safe_survival)
    )
    root = _halley_step(a, b, x, residual, bkd)

    root = bkd.where(at_one | collapsed_low, 0.0, root)
    return bkd.where(at_zero | collapsed_high, 1.0, root)


def _halley_step(
    a: Array, b: Array, x: Array, residual: Array, bkd: Backend[Array]
) -> Array:
    """One Halley step from ``x`` towards the root of ``I_x(a, b) - p``,
    given ``residual = I_x(a, b) - p`` however it was formed."""
    log_density = (
        (a - 1.0) * bkd.log(x) + (b - 1.0) * bkd.log1p(-x) - log_beta(a, b, bkd)
    )
    step = residual * bkd.exp(-log_density)
    log_density_slope = (a - 1.0) / x - (b - 1.0) / (1.0 - x)
    return x - step - 0.5 * log_density_slope * step * step


def _regularized_incomplete_beta_pair(
    a: Array, b: Array, x: Array, bkd: Backend[Array], niterations: int
) -> Tuple[Array, Array]:
    """``(I_x(a, b), 1 - I_x(a, b))``, each to full relative accuracy:
    the fraction an element runs computes one of them directly."""
    swap = x > (a + 1.0) / (a + b + 2.0)
    p = bkd.where(swap, b, a)
    q = bkd.where(swap, a, b)
    # 1 - x is accurate to rounding: exact for x >= 1/2, and at least 1/2
    # (so within eps relative) for x < 1/2.
    y = bkd.where(swap, 1.0 - x, x)

    floor = bkd.eps() ** 2
    pq = p + q
    c = bkd.ones_like(y)
    d = 1.0 - pq * y / (p + 1.0)
    d = 1.0 / bkd.where(bkd.abs(d) < floor, floor, d)
    h = d
    for m in range(1, niterations + 1):
        two_m = 2.0 * float(m)
        # The even term, then the odd term, of the fraction.
        for term in (
            float(m) * (q - float(m)) * y / ((p - 1.0 + two_m) * (p + two_m)),
            -(p + float(m)) * (pq + float(m)) * y / ((p + two_m) * (p + 1.0 + two_m)),
        ):
            d = 1.0 + term * d
            d = 1.0 / bkd.where(bkd.abs(d) < floor, floor, d)
            c = 1.0 + term / c
            c = bkd.where(bkd.abs(c) < floor, floor, c)
            h = h * d * c

    # y^p (1 - y)^q / (p B(p, q))
    log_prefactor = (
        p * bkd.log(y) + q * bkd.log1p(-y) - log_beta(p, q, bkd) - bkd.log(p)
    )
    value = bkd.exp(log_prefactor) * h
    return bkd.where(swap, 1.0 - value, value), bkd.where(swap, value, 1.0 - value)


def log_beta(a: Array, b: Array, bkd: Backend[Array]) -> Array:
    """``log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b)``.

    With ``L`` the larger shape and ``s`` the smaller, ``lgamma(L)`` and
    ``lgamma(L + s)`` cancel almost entirely when ``L`` is large (both
    about 5905 at L = 1000, s = 0.2, differing by 1.4), so their rounding
    becomes the error: 4.4e-11 relative in ``I`` there. For
    ``L >= 10`` their difference is formed from the Stirling series as
    ``-(L - 1/2) log1p(s/L) - s log(L + s) + s + c(L) - c(L + s)``, in
    which nothing large cancels.
    """
    large = bkd.where(a >= b, a, b)
    small = bkd.where(a >= b, b, a)
    plain = bkd.gammaln(a) + bkd.gammaln(b) - bkd.gammaln(a + b)
    use_stirling = large >= STIRLING_FROM
    # A shape the Stirling form can take, wherever the element uses plain.
    big = bkd.where(use_stirling, large, STIRLING_FROM)
    difference = (
        -(big - 0.5) * bkd.log1p(small / big)
        - small * bkd.log(big + small)
        + small
        + stirling_correction(big, bkd)
        - stirling_correction(big + small, bkd)
    )
    stable = bkd.gammaln(small) + difference
    return bkd.where(use_stirling, stable, plain)
