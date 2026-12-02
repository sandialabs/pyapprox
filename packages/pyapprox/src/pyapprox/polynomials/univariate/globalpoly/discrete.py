"""Discrete orthonormal polynomials.

This module provides polynomials orthogonal with respect to discrete
probability distributions:
- Krawtchouk: Binomial distribution
- Hahn: Hypergeometric distribution
- Charlier: Poisson distribution
- DiscreteChebyshev: Uniform discrete distribution
"""

import math
from typing import Generic, List, Optional

from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
    extend_recurrence_rows,
)
from pyapprox.util.backends.protocols import Array, Backend


def _recurrence_array(a: List[float], b: List[float], bkd: Backend[Array]) -> Array:
    """Stack the a and b coefficients into shape (nrows, 2)."""
    if len(a) == 0:
        return bkd.zeros((0, 2))
    return bkd.stack([bkd.asarray(a), bkd.asarray(b)], axis=1)


def _general_rows(start: int, nterms: int, bkd: Backend[Array]) -> Optional[Array]:
    """Indices ``max(1, start)`` to ``nterms - 1`` as reals, or None.

    Row 0 takes ``b_0 = 1`` and is kept out of the general formulas: their
    square root vanishes there, and its infinite derivative would turn the
    gradient NaN even for a value later discarded.
    """
    first = max(1, start)
    if nterms <= first:
        return None
    return bkd.arange(first, nterms, dtype=bkd.real_dtype())


def _stack_unit_b0(
    a_col: Array, b_general: Optional[Array], start: int, bkd: Backend[Array]
) -> Array:
    """Stack ``a`` beside ``b``, prefixing ``b_0 = 1`` when row 0 is included."""
    b_parts = [bkd.ones((1,))] if start == 0 else []
    if b_general is not None:
        b_parts.append(b_general)
    return bkd.stack([a_col, bkd.concatenate(b_parts)], axis=1)


def _check_krawtchouk(n_trials: int, p: Array, bkd: Backend[Array]) -> None:
    if not 0 < bkd.to_float(p) < 1:
        raise ValueError(f"p must be in (0, 1), got {bkd.to_float(p)}")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")


def _krawtchouk_rows(
    nterms: int, n_trials: int, p: Array, bkd: Backend[Array], start: int
) -> Array:
    """Rows ``start`` to ``nterms - 1``, without checking the parameters."""
    if nterms > n_trials + 1:
        raise ValueError(
            f"nterms ({nterms}) cannot exceed n_trials + 1 ({n_trials + 1})"
        )
    if start >= nterms:
        return bkd.zeros((0, 2))
    kk = bkd.arange(start, nterms, dtype=bkd.real_dtype())
    # a_k = p*(n-k) + k*(1-p)
    a_col = p * (n_trials - kk) + kk * (1.0 - p)
    # b_0 = 1 (probability measure); b_k = sqrt(p*(1-p)*k*(n-k+1)), k >= 1
    general = _general_rows(start, nterms, bkd)
    b_general = (
        None
        if general is None
        else bkd.sqrt(p * (1.0 - p) * general * (n_trials - general + 1.0))
    )
    return _stack_unit_b0(a_col, b_general, start, bkd)


def krawtchouk_recurrence(
    nterms: int,
    n_trials: int,
    p: Array,
    bkd: Backend[Array],
    start: int = 0,
) -> Array:
    """Compute rows ``start`` to ``nterms - 1`` of the Krawtchouk recurrence.

    Krawtchouk polynomials are orthogonal with respect to the
    Binomial(n_trials, p) distribution.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    n_trials : int
        Number of trials in binomial distribution.
    p : Array
        Success probability (0-d, 0 < p < 1). Its gradient flows through
        the rows.
    bkd : Backend[Array]
        Computational backend.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms - start, 2), or (0, 2) if
        ``start >= nterms``.
    """
    _check_krawtchouk(n_trials, p, bkd)
    return _krawtchouk_rows(nterms, n_trials, p, bkd, start)


class KrawtchoukRecurrence(Generic[Array]):
    """Recurrence of the Krawtchouk polynomials (Binomial(n_trials, p)).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    n_trials : int
        Number of trials in binomial distribution.
    p : Array
        Success probability (0-d, 0 < p < 1). Its gradient flows through
        the rows.
    """

    def __init__(self, bkd: Backend[Array], n_trials: int, p: Array) -> None:
        _check_krawtchouk(n_trials, p, bkd)
        self._bkd = bkd
        self._n_trials = n_trials
        self._p = p

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def _rows(self, start: int, nterms: int) -> Array:
        return _krawtchouk_rows(nterms, self._n_trials, self._p, self._bkd, start)

    def __repr__(self) -> str:
        return (
            f"KrawtchoukRecurrence(n_trials={self._n_trials}, "
            f"p={self._bkd.to_float(self._p)})"
        )


class KrawtchoukPolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Krawtchouk orthonormal polynomial basis.

    Orthogonal with respect to Binomial(n_trials, p) distribution.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    n_trials : int
        Number of trials in binomial distribution.
    p : float
        Success probability (0 < p < 1).
    """

    # Operates in physical domain (binomial support {0, 1, ..., n_trials})
    _operates_in_physical_domain = True

    def __init__(
        self,
        bkd: Backend[Array],
        n_trials: int,
        p: float,
    ) -> None:
        super().__init__(KrawtchoukRecurrence(bkd, n_trials, bkd.asarray(p)))


def hahn_recurrence(
    nterms: int,
    N: int,
    alpha: Array,
    beta: Array,
    bkd: Backend[Array],
    start: int = 0,
) -> Array:
    r"""Compute rows ``start`` to ``nterms - 1`` of the Hahn recurrence.

    Hahn polynomials are orthogonal on :math:`\{0, 1, \ldots, N\}` with
    respect to the weight

    .. math:: w(x) \propto \binom{\alpha + x}{x} \binom{\beta + N - x}{N - x}.

    For :math:`\alpha, \beta > -1` this is the beta-binomial
    distribution with parameters :math:`(N, \alpha + 1, \beta + 1)`. For
    :math:`\alpha = -K - 1`, :math:`\beta = -(M - K) - 1` with
    :math:`K, M - K \ge N` it is the hypergeometric distribution of
    :math:`N` draws from a population of :math:`M` holding :math:`K`
    successes.

    The monic recurrence is
    :math:`x p_n = p_{n+1} + (A_n + C_n) p_n + A_{n-1} C_n p_{n-1}` with

    .. math::

        A_n = \frac{(n + \alpha + \beta + 1)(n + \alpha + 1)(N - n)}
                   {(2n + \alpha + \beta + 1)(2n + \alpha + \beta + 2)},
        \qquad
        C_n = \frac{n (n + \alpha + \beta + N + 1)(n + \beta)}
                   {(2n + \alpha + \beta)(2n + \alpha + \beta + 1)},

    so :math:`a_n = A_n + C_n` and :math:`b_n = \sqrt{A_{n-1} C_n}`
    (Koekoek and Swarttouw, "The Askey-scheme of hypergeometric
    orthogonal polynomials", section 1.5). :math:`A_0` is evaluated in
    its cancelled form :math:`(\alpha + 1) N / (\alpha + \beta + 2)`,
    which also covers :math:`\alpha + \beta = -1`.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    N : int
        Largest support point; the support is {0, 1, ..., N}.
    alpha : Array
        First shape parameter (0-d, alpha > -1 or alpha < -N). Its
        gradient flows through the rows.
    beta : Array
        Second shape parameter (0-d, beta > -1 or beta < -N). Its gradient
        flows through the rows.
    bkd : Backend[Array]
        Computational backend.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms - start, 2), or (0, 2) if
        ``start >= nterms``.
    """
    if nterms > N + 1:
        raise ValueError(f"nterms ({nterms}) cannot exceed N + 1 ({N + 1})")
    if start >= nterms:
        return bkd.zeros((0, 2))

    def coef_a(n: Array) -> Array:
        s = 2.0 * n + alpha + beta
        return (n + alpha + beta + 1) * (n + alpha + 1) * (N - n) / ((s + 1) * (s + 2))

    def coef_c(n: Array) -> Array:
        s = 2.0 * n + alpha + beta
        return n * (n + alpha + beta + N + 1) * (n + beta) / (s * (s + 1))

    # A_0 in its cancelled form, never through coef_a, whose 0/0 at
    # alpha + beta = -1 would make the value and the gradient NaN
    a0 = bkd.reshape((alpha + 1) * N / (alpha + beta + 2), (1,))
    a_parts = [a0] if start == 0 else []
    general = _general_rows(start, nterms, bkd)
    b_general = None
    if general is not None:
        a_parts.append(coef_a(general) + coef_c(general))
        # A_{n-1}; for n = 1 that is A_0
        if start <= 1:
            a_prev = bkd.concatenate([a0, coef_a(general[1:] - 1.0)])
        else:
            a_prev = coef_a(general - 1.0)
        b_general = bkd.sqrt(a_prev * coef_c(general))
    return _stack_unit_b0(bkd.concatenate(a_parts), b_general, start, bkd)


class HahnRecurrence(Generic[Array]):
    """Recurrence of the Hahn polynomials on {0, 1, ..., N}.

    See :func:`hahn_recurrence` for the weight and parameter ranges.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    N : int
        Largest support point.
    alpha : Array
        First shape parameter (0-d, alpha > -1 or alpha < -N). Its
        gradient flows through the rows.
    beta : Array
        Second shape parameter (0-d, beta > -1 or beta < -N). Its gradient
        flows through the rows.
    """

    def __init__(self, bkd: Backend[Array], N: int, alpha: Array, beta: Array) -> None:
        self._bkd = bkd
        self._N = N
        self._alpha = alpha
        self._beta = beta

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def _rows(self, start: int, nterms: int) -> Array:
        return hahn_recurrence(
            nterms, self._N, self._alpha, self._beta, self._bkd, start=start
        )

    def __repr__(self) -> str:
        return (
            f"HahnRecurrence(N={self._N}, alpha={self._bkd.to_float(self._alpha)}, "
            f"beta={self._bkd.to_float(self._beta)})"
        )


class HahnPolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Hahn orthonormal polynomial basis.

    Orthogonal on {0, 1, ..., N} with respect to the beta-binomial
    distribution (N, alpha + 1, beta + 1) for alpha, beta > -1, and the
    hypergeometric distribution of N draws from M items holding K
    successes for alpha = -K - 1, beta = -(M - K) - 1 (see
    :func:`hahn_recurrence`).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    N : int
        Largest support point; for the hypergeometric, the number of draws.
    alpha : float
        First shape parameter (alpha > -1 or alpha < -N).
    beta : float
        Second shape parameter (beta > -1 or beta < -N).
    """

    # Operates in physical domain (support {0, 1, ..., N})
    _operates_in_physical_domain = True

    def __init__(
        self,
        bkd: Backend[Array],
        N: int,
        alpha: float,
        beta: float,
    ) -> None:
        super().__init__(HahnRecurrence(bkd, N, bkd.asarray(alpha), bkd.asarray(beta)))


def _check_charlier(mu: Array, bkd: Backend[Array]) -> None:
    if bkd.to_float(mu) <= 0:
        raise ValueError(f"mu must be > 0, got {bkd.to_float(mu)}")


def _charlier_rows(nterms: int, mu: Array, bkd: Backend[Array], start: int) -> Array:
    """Rows ``start`` to ``nterms - 1``, without checking ``mu``."""
    if start >= nterms:
        return bkd.zeros((0, 2))
    # a_k = mu + k
    a_col = mu + bkd.arange(start, nterms, dtype=bkd.real_dtype())
    # b_0 = 1 (probability measure); b_k = sqrt(mu * k) for k >= 1
    general = _general_rows(start, nterms, bkd)
    b_general = None if general is None else bkd.sqrt(mu * general)
    return _stack_unit_b0(a_col, b_general, start, bkd)


def charlier_recurrence(
    nterms: int,
    mu: Array,
    bkd: Backend[Array],
    start: int = 0,
) -> Array:
    """Compute rows ``start`` to ``nterms - 1`` of the Charlier recurrence.

    Charlier polynomials are orthogonal with respect to the
    Poisson(mu) distribution.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    mu : Array
        Poisson rate parameter (0-d, mu > 0). Its gradient flows through
        the rows.
    bkd : Backend[Array]
        Computational backend.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms - start, 2), or (0, 2) if
        ``start >= nterms``.
    """
    _check_charlier(mu, bkd)
    return _charlier_rows(nterms, mu, bkd, start)


class CharlierRecurrence(Generic[Array]):
    """Recurrence of the Charlier polynomials (Poisson(mu)).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    mu : Array
        Poisson rate parameter (0-d, mu > 0). Its gradient flows through
        the rows.
    """

    def __init__(self, bkd: Backend[Array], mu: Array) -> None:
        _check_charlier(mu, bkd)
        self._bkd = bkd
        self._mu = mu

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def _rows(self, start: int, nterms: int) -> Array:
        return _charlier_rows(nterms, self._mu, self._bkd, start)

    def __repr__(self) -> str:
        return f"CharlierRecurrence(mu={self._bkd.to_float(self._mu)})"


class CharlierPolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Charlier orthonormal polynomial basis.

    Orthogonal with respect to Poisson(mu) distribution.

    This polynomial operates in physical domain - it expects samples
    directly from the Poisson support {0, 1, 2, ...}.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    mu : float
        Poisson rate parameter (mu > 0).
    """

    # Operates in physical domain (Poisson support {0, 1, 2, ...})
    _operates_in_physical_domain = True

    def __init__(
        self,
        bkd: Backend[Array],
        mu: float,
    ) -> None:
        super().__init__(CharlierRecurrence(bkd, bkd.asarray(mu)))


def discrete_chebyshev_recurrence(
    nterms: int,
    N: int,
    bkd: Backend[Array],
    start: int = 0,
) -> Array:
    """Compute rows ``start`` to ``nterms - 1`` of the discrete Chebyshev recurrence.

    Discrete Chebyshev polynomials are orthogonal with respect to
    the uniform discrete distribution on N points {0, 1, ..., N-1}.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    N : int
        Number of discrete points.
    bkd : Backend[Array]
        Computational backend.
    start : int
        First row to compute. Default 0.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms - start, 2), or (0, 2) if
        ``start >= nterms``.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if nterms > N:
        raise ValueError(f"nterms ({nterms}) cannot exceed N ({N})")

    rows = range(start, nterms)
    # a_k = (N-1)/2 (constant for symmetric measure)
    a = [0.5 * N * (1.0 - 1.0 / N) for _ in rows]
    # b_0 = 1 (probability measure)
    # b_k^2 = 0.25 * N^2 * (1 - (k/N)^2) / (4 - 1/k^2) for k >= 1
    b = [
        1.0
        if kk == 0
        else math.sqrt(0.25 * N * N * (1 - (kk * 1.0 / N) ** 2) / (4 - 1.0 / kk**2))
        for kk in rows
    ]
    return _recurrence_array(a, b, bkd)


class DiscreteChebyshevRecurrence(Generic[Array]):
    """Recurrence of the discrete Chebyshev polynomials on {0, ..., N-1}.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    N : int
        Number of discrete points.
    """

    def __init__(self, bkd: Backend[Array], N: int) -> None:
        if N < 1:
            raise ValueError(f"N must be >= 1, got {N}")
        self._bkd = bkd
        self._N = N

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def extend(self, ab: Optional[Array], nterms: int) -> Array:
        """Return ``nterms`` rows, computing only those ``ab`` lacks."""
        return extend_recurrence_rows(ab, nterms, self._rows, self._bkd)

    def _rows(self, start: int, nterms: int) -> Array:
        return discrete_chebyshev_recurrence(nterms, self._N, self._bkd, start=start)

    def __repr__(self) -> str:
        return f"DiscreteChebyshevRecurrence(N={self._N})"


class DiscreteChebyshevPolynomial1D(OrthonormalPolynomial1D[Array], Generic[Array]):
    """Discrete Chebyshev orthonormal polynomial basis.

    Orthogonal with respect to uniform discrete distribution
    on N points {0, 1, ..., N-1}.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    N : int
        Number of discrete points.
    """

    # Operates in physical domain (support {0, 1, ..., N-1})
    _operates_in_physical_domain = True

    def __init__(
        self,
        bkd: Backend[Array],
        N: int,
    ) -> None:
        super().__init__(DiscreteChebyshevRecurrence(bkd, N))
