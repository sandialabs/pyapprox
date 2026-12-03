"""One-sided limits of a density at an end of its support.

Near a support end at distance ``d >= 0`` a Gamma or Beta density is
``f = K d^e exp(s(d))`` with ``s`` smooth and ``s(0) = 0``: ``e`` is the
exponent at that end, ``K`` the density's prefactor there and
``r = s'(0)`` the slope of the smooth part. At ``d = 0`` the formulas in
``d`` evaluate ``e log(0)`` or ``e / 0``, which are NaN or carry the
wrong sign when ``e = 0``; these return the limits as ``d -> 0+``
instead. The limits jump as ``e`` crosses 0 (and 1 for ``f'``), so they
are those of the exponent held.

The functions take the end's points as a mask and keep them out of
every ``log`` and division, so no NaN or infinity enters the gradient of
any other point.
"""

import math

from pyapprox.util.backends.protocols import Array, Backend


def power_log(
    bkd: Backend[Array], exponent: Array, distance: Array, at_end: Array
) -> Array:
    """``exponent * log(distance)``, its limit where ``at_end``.

    The limit is ``xlogy(exponent, 0)``: ``-inf`` for ``exponent > 0``,
    0 for ``exponent = 0``, ``+inf`` below. It depends on ``exponent``
    but not on ``distance``, whose derivative there is zero.
    """
    safe = bkd.where(at_end, 1.0, distance)
    at_zero = bkd.xlogy(exponent, bkd.zeros_like(distance))
    return bkd.where(at_end, at_zero, bkd.xlogy(exponent, safe))


def log_slope_limit(bkd: Backend[Array], exponent: Array, slope: Array) -> Array:
    """Limit of ``d/dd log f = exponent / d + s'(d)`` as ``d -> 0+``.

    ``+inf`` for ``exponent > 0``, ``slope`` (``s'(0)``) for
    ``exponent = 0``, ``-inf`` below.
    """
    return bkd.where(
        exponent > 0.0, math.inf, bkd.where(exponent < 0.0, -math.inf, slope)
    )


def slope_limit(
    bkd: Backend[Array], exponent: Array, prefactor: Array, slope: Array
) -> Array:
    """Limit of ``d/dd f`` for ``f = K d^e exp(s(d))`` as ``d -> 0+``.

    ``f' = K d^(e-1) exp(s) (e + d s')``: 0 for ``e > 1``, ``K`` for
    ``e = 1``, ``+inf`` for ``0 < e < 1``, ``K s'(0)`` for ``e = 0``,
    ``-inf`` below.
    """
    below_one = bkd.where(
        exponent > 0.0,
        math.inf,
        bkd.where(exponent < 0.0, -math.inf, prefactor * slope),
    )
    return bkd.where(
        exponent > 1.0, 0.0, bkd.where(bkd.equal(exponent, 1.0), prefactor, below_one)
    )
