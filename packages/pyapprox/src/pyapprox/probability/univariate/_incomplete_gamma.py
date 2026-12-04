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
"""

import math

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
    log_ratio = bkd.where(bkd.abs(s) < 0.5, bkd.log1p(s), bkd.log(ratio))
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

    return bkd.where(series, p_series, 1.0 - q_fraction)
