"""Ratios that are 1 at 0, for factoring a parameter out exactly.

A copula whose independence member sits at theta = 0 has terms like
``log1p(expm1(theta l)) / theta``. Divided as written they are 0/0 at
theta = 0, and an autodiff graph through the division gives NaN there
even when a ``where`` discards the value. Writing
``expm1(z) = z exprel(z)`` and ``log1p(r) = r log1p_ratio(r)`` cancels
the theta symbolically, leaving functions analytic through 0 whose
derivatives autodiff gets right at 0 itself.

Each ratio is summed from its Taylor series below ``|x| = 1e-4`` (the
first omitted term is below 1e-20 relative there) and computed directly
elsewhere, from an input the series branch replaces with 1, so neither
branch sends NaN into the gradient.
"""

from pyapprox.util.backends.protocols import Array, Backend

_SERIES_BELOW = 1e-4


def exprel(bkd: Backend[Array], z: Array) -> Array:
    """``expm1(z) / z``, 1 at ``z = 0``."""
    small = bkd.abs(z) < _SERIES_BELOW
    zs = bkd.where(small, z, 0.0)
    series = 1.0 + zs * (1.0 / 2.0 + zs * (1.0 / 6.0 + zs * (1.0 / 24.0)))
    zd = bkd.where(small, 1.0, z)
    return bkd.where(small, series, bkd.expm1(zd) / zd)


def log1p_ratio(bkd: Backend[Array], r: Array) -> Array:
    """``log1p(r) / r`` for ``r > -1``, 1 at ``r = 0``."""
    small = bkd.abs(r) < _SERIES_BELOW
    rs = bkd.where(small, r, 0.0)
    series = 1.0 + rs * (-1.0 / 2.0 + rs * (1.0 / 3.0 + rs * (-1.0 / 4.0)))
    rd = bkd.where(small, 1.0, r)
    return bkd.where(small, series, bkd.log1p(rd) / rd)


def sinhc(bkd: Backend[Array], x: Array) -> Array:
    """``sinh(x) / x``, 1 at ``x = 0``."""
    small = bkd.abs(x) < _SERIES_BELOW
    xs = bkd.where(small, x, 0.0)
    x2 = xs * xs
    series = 1.0 + x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0))
    xd = bkd.where(small, 1.0, x)
    return bkd.where(small, series, bkd.sinh(xd) / xd)
