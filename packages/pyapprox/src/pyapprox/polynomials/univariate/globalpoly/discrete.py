"""Discrete orthonormal polynomials.

This module provides polynomials orthogonal with respect to discrete
probability distributions:
- Krawtchouk: Binomial distribution
- Hahn: Hypergeometric distribution
- Charlier: Poisson distribution
- DiscreteChebyshev: Uniform discrete distribution
"""

import math
from typing import Generic, List

from pyapprox.polynomials.univariate.globalpoly.orthopoly_base import (
    OrthonormalPolynomial1D,
)
from pyapprox.util.backends.protocols import Array, Backend


def _recurrence_array(a: List[float], b: List[float], bkd: Backend[Array]) -> Array:
    """Stack the a and b coefficients into shape (nterms, 2)."""
    return bkd.stack([bkd.asarray(a), bkd.asarray(b)], axis=1)


def krawtchouk_recurrence(
    nterms: int,
    n_trials: int,
    p: float,
    bkd: Backend[Array],
) -> Array:
    """Compute recursion coefficients for Krawtchouk polynomials.

    Krawtchouk polynomials are orthogonal with respect to the
    Binomial(n_trials, p) distribution.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    n_trials : int
        Number of trials in binomial distribution.
    p : float
        Success probability (0 < p < 1).
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms, 2)
    """
    if not 0 < p < 1:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if nterms > n_trials + 1:
        raise ValueError(
            f"nterms ({nterms}) cannot exceed n_trials + 1 ({n_trials + 1})"
        )

    # a_k = p*(n-k) + k*(1-p)
    a = [p * (n_trials - kk) + kk * (1 - p) for kk in range(nterms)]
    # b_0 = 1 (probability measure)
    # b_k = sqrt(p*(1-p)*k*(n-k+1)) for k >= 1
    b = [1.0] + [
        math.sqrt(p * (1 - p) * kk * (n_trials - kk + 1)) for kk in range(1, nterms)
    ]
    return _recurrence_array(a, b, bkd)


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
    ):
        if not 0 < p < 1:
            raise ValueError(f"p must be in (0, 1), got {p}")
        if n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {n_trials}")
        self._n_trials = n_trials
        self._p = p
        super().__init__(bkd)

    @property
    def n_trials(self) -> int:
        """Return number of trials."""
        return self._n_trials

    @property
    def p(self) -> float:
        """Return success probability."""
        return self._p

    def _get_recursion_coefficients(self, nterms: int) -> Array:
        return krawtchouk_recurrence(nterms, self._n_trials, self._p, self._bkd)

    def __repr__(self) -> str:
        return (
            f"KrawtchoukPolynomial1D(n_trials={self._n_trials}, "
            f"p={self._p}, nterms={self.nterms()})"
        )


def hahn_recurrence(
    nterms: int,
    N: int,
    alpha: float,
    beta: float,
    bkd: Backend[Array],
) -> Array:
    r"""Compute recursion coefficients for Hahn polynomials.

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
    alpha : float
        First shape parameter (alpha > -1 or alpha < -N).
    beta : float
        Second shape parameter (beta > -1 or beta < -N).
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms, 2)
    """
    if nterms > N + 1:
        raise ValueError(f"nterms ({nterms}) cannot exceed N + 1 ({N + 1})")

    def coef_a(n: int) -> float:
        if n == 0:
            return (alpha + 1) * N / (alpha + beta + 2)
        s = 2 * n + alpha + beta
        return (n + alpha + beta + 1) * (n + alpha + 1) * (N - n) / ((s + 1) * (s + 2))

    def coef_c(n: int) -> float:
        s = 2 * n + alpha + beta
        return n * (n + alpha + beta + N + 1) * (n + beta) / (s * (s + 1))

    a = [coef_a(0)] + [coef_a(n) + coef_c(n) for n in range(1, nterms)]
    # b_0 = 1 (probability measure)
    b = [1.0] + [math.sqrt(coef_a(n - 1) * coef_c(n)) for n in range(1, nterms)]
    return _recurrence_array(a, b, bkd)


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
    ):
        self._N = N
        self._alpha = alpha
        self._beta = beta
        super().__init__(bkd)

    @property
    def N(self) -> int:
        """Return population size parameter."""
        return self._N

    @property
    def alpha(self) -> float:
        """Return first shape parameter."""
        return self._alpha

    @property
    def beta(self) -> float:
        """Return second shape parameter."""
        return self._beta

    def _get_recursion_coefficients(self, nterms: int) -> Array:
        return hahn_recurrence(nterms, self._N, self._alpha, self._beta, self._bkd)

    def __repr__(self) -> str:
        return (
            f"HahnPolynomial1D(N={self._N}, alpha={self._alpha}, "
            f"beta={self._beta}, nterms={self.nterms()})"
        )


def charlier_recurrence(
    nterms: int,
    mu: float,
    bkd: Backend[Array],
) -> Array:
    """Compute recursion coefficients for Charlier polynomials.

    Charlier polynomials are orthogonal with respect to the
    Poisson(mu) distribution.

    Parameters
    ----------
    nterms : int
        Number of terms (recursion coefficients).
    mu : float
        Poisson rate parameter (mu > 0).
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms, 2)
    """
    if mu <= 0:
        raise ValueError(f"mu must be > 0, got {mu}")

    # a_k = mu + k
    a = [mu + kk for kk in range(nterms)]
    # b_0 = 1 (probability measure)
    # b_k = sqrt(mu * k) for k >= 1
    b = [1.0] + [math.sqrt(mu * kk) for kk in range(1, nterms)]
    return _recurrence_array(a, b, bkd)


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
    ):
        if mu <= 0:
            raise ValueError(f"mu must be > 0, got {mu}")
        self._mu = mu
        super().__init__(bkd)

    @property
    def mu(self) -> float:
        """Return Poisson rate parameter."""
        return self._mu

    def _get_recursion_coefficients(self, nterms: int) -> Array:
        return charlier_recurrence(nterms, self._mu, self._bkd)

    def __repr__(self) -> str:
        return f"CharlierPolynomial1D(mu={self._mu}, nterms={self.nterms()})"


def discrete_chebyshev_recurrence(
    nterms: int,
    N: int,
    bkd: Backend[Array],
) -> Array:
    """Compute recursion coefficients for discrete Chebyshev polynomials.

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

    Returns
    -------
    Array
        Recursion coefficients. Shape: (nterms, 2)
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if nterms > N:
        raise ValueError(f"nterms ({nterms}) cannot exceed N ({N})")

    # a_k = (N-1)/2 (constant for symmetric measure)
    a = [0.5 * N * (1.0 - 1.0 / N)] * nterms
    # b_0 = 1 (probability measure)
    # b_k^2 = 0.25 * N^2 * (1 - (k/N)^2) / (4 - 1/k^2) for k >= 1
    b = [1.0] + [
        math.sqrt(0.25 * N * N * (1 - (kk * 1.0 / N) ** 2) / (4 - 1.0 / kk**2))
        for kk in range(1, nterms)
    ]
    return _recurrence_array(a, b, bkd)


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
    ):
        if N < 1:
            raise ValueError(f"N must be >= 1, got {N}")
        self._N = N
        super().__init__(bkd)

    @property
    def N(self) -> int:
        """Return number of discrete points."""
        return self._N

    def _get_recursion_coefficients(self, nterms: int) -> Array:
        return discrete_chebyshev_recurrence(nterms, self._N, self._bkd)

    def __repr__(self) -> str:
        return f"DiscreteChebyshevPolynomial1D(N={self._N}, nterms={self.nterms()})"
