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
"""

import math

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
    return bkd.where(swap, 1.0 - value, value)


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
