"""
Frank copula.

The Frank copula with parameter theta != 0 has CDF:
    C(u1, u2) = -1/theta * log(1 + (e^{-theta u1}-1)(e^{-theta u2}-1)
                / (e^{-theta}-1))

The parameter theta can be any nonzero real number (positive for
positive dependence, negative for negative dependence). It is stored
directly as a HyperParameter with wide bounds.

The textbook forms divide by ``(e^{-theta} - 1) + (e^{-theta u1} - 1)
(e^{-theta u2} - 1)``, whose terms are both near 1 in size when
theta is large and positive and cancel (at theta = 50, u = (0.8, 0.9)
to 0). With ``t = |theta|`` and ``u1`` reflected to ``1 - u1`` for
negative theta (``C_{-theta}(u1, u2) = u2 - C_theta(1 - u1, u2)``), that
denominator is ``-2 exp(-theta (u1 + u2) / 2 - theta / 4) G`` with

    G = 2 sinh(t/4) cosh(t (u1 - u2) / 2)
        + 2 exp(-t/4) sinh(t (1 - 2 u2) / 4) sinh(t (2 u1 - 1) / 4),

whose two terms never cancel by more than a small factor, for small and
large ``t`` alike. The density is bounded and positive on the closed
square, so nothing is clipped and no end needs a limit.
"""

import math
from fractions import Fraction
from typing import Generic

import numpy as np

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameter,
    HyperParameterList,
)

# Gauss-Legendre quadrature for Debye function
# Use np to avoid cicular imports with pyapprox gauss quadrature module
_GL_NODES_32, _GL_WEIGHTS_32 = np.polynomial.legendre.leggauss(32)

# (t/2) coth(t/2) - 1 = sum_{n >= 1} B_{2n} t^{2n} / (2n)!, B the
# Bernoulli numbers B_2 ... B_24. Below |t| = 1 the first omitted term is
# 1e-18 relative to the sum (the series converges for |t| < 2 pi).
_COTH_SERIES = tuple(
    float(Fraction(numerator, denominator) / math.factorial(2 * n))
    for n, (numerator, denominator) in enumerate(
        (
            (1, 6),
            (-1, 30),
            (1, 42),
            (-1, 30),
            (5, 66),
            (-691, 2730),
            (7, 6),
            (-3617, 510),
            (43867, 798),
            (-174611, 330),
            (854513, 138),
            (-236364091, 2730),
        ),
        start=1,
    )
)


def _scaled_denominator(bkd: Backend[Array], t: Array, u1: Array, u2: Array) -> Array:
    """``G(t; u1, u2)`` of the module docstring, for ``t > 0``: positive
    on the closed unit square, with no cancellation."""
    quarter = 0.25 * t
    return 2.0 * bkd.sinh(quarter) * bkd.cosh(0.5 * t * (u1 - u2)) + 2.0 * bkd.exp(
        -quarter
    ) * bkd.sinh(quarter * (1.0 - 2.0 * u2)) * bkd.sinh(quarter * (2.0 * u1 - 1.0))


class FrankCopula(Generic[Array]):
    """
    Frank copula with parameter theta != 0.

    No tail dependence (symmetric copula).

    Parameters
    ----------
    theta : float
        Dependence parameter, must be != 0.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, theta: float, bkd: Backend[Array]):
        if theta == 0.0:
            raise ValueError("theta must be != 0 for Frank copula")
        self._bkd = bkd
        self._hyp = HyperParameter(
            name="theta",
            nparams=1,
            values=bkd.asarray([theta]),
            bounds=(-50.0, 50.0),
            bkd=bkd,
        )
        self._hyp_list = HyperParameterList([self._hyp])
        # Precompute GL nodes/weights for Debye function
        self._gl_nodes = bkd.asarray(_GL_NODES_32)
        self._gl_weights = bkd.asarray(_GL_WEIGHTS_32)

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        return self._bkd

    def nparams(self) -> int:
        """Return the number of free parameters."""
        return 1

    def hyp_list(self) -> HyperParameterList[Array]:
        """Return the hyperparameter list for optimization."""
        return self._hyp_list

    def _theta(self) -> Array:
        """Get the copula parameter."""
        return self._hyp.get_values()[0]

    def _validate_input(self, u: Array) -> None:
        """Validate that input is 2D with shape (2, nsamples)."""
        if u.ndim != 2:
            raise ValueError(
                f"Expected 2D array with shape (2, nsamples), got {u.ndim}D"
            )
        if u.shape[0] != 2:
            raise ValueError(f"Expected 2 variables, got {u.shape[0]}")

    def _validate_h_input(self, u1: Array, u2: Array) -> None:
        """Validate h-function inputs."""
        if u1.ndim != 2 or u1.shape[0] != 1:
            raise ValueError(f"u1 must have shape (1, nsamples), got {u1.shape}")
        if u2.ndim != 2 or u2.shape[0] != 1:
            raise ValueError(f"u2 must have shape (1, nsamples), got {u2.shape}")

    def _reflected(self, theta: Array, u1: Array) -> Array:
        """``u1`` for positive theta, ``1 - u1`` for negative."""
        return self._bkd.where(theta > 0.0, u1, 1.0 - u1)

    def logpdf(self, u: Array) -> Array:
        """
        Evaluate the log copula density.

        c(u1,u2) = -theta*(e^{-theta}-1)*e^{-theta*(u1+u2)}
                   / ((e^{-theta}-1) + (e^{-theta*u1}-1)(e^{-theta*u2}-1))^2

        computed as ``t sinh(t/2) / (2 G^2)`` (module docstring).

        Parameters
        ----------
        u : Array
            Points in [0,1]^2. Shape: (2, nsamples)

        Returns
        -------
        Array
            Log copula density values. Shape: (1, nsamples)
        """
        self._validate_input(u)
        bkd = self._bkd
        theta = self._theta()
        t = bkd.abs(theta)
        u1 = self._reflected(theta, u[0:1, :])
        log_scale = bkd.log(0.5 * t * bkd.sinh(0.5 * t))
        return log_scale - 2.0 * bkd.log(_scaled_denominator(bkd, t, u1, u[1:2, :]))

    def h_function(self, u1: Array, u2: Array) -> Array:
        """
        Conditional CDF: h(u1|u2) = dC/du2.

        h(u1|u2) = e^{-theta u2} (e^{-theta u1} - 1)
                   / ((e^{-theta} - 1) + (e^{-theta u1} - 1)(e^{-theta u2} - 1))

        computed as ``exp(theta (1 - 2 u2) / 4) sinh(t u1 / 2) / G``
        (module docstring), which keeps its relative accuracy as u1 -> 0.

        Parameters
        ----------
        u1 : Array
            First variable values. Shape: (1, nsamples)
        u2 : Array
            Conditioning variable values. Shape: (1, nsamples)

        Returns
        -------
        Array
            Conditional CDF values in [0, 1]. Shape: (1, nsamples)
        """
        self._validate_h_input(u1, u2)
        bkd = self._bkd
        theta = self._theta()
        t = bkd.abs(theta)
        numer = bkd.exp(0.25 * theta * (1.0 - 2.0 * u2)) * bkd.sinh(0.5 * t * u1)
        return numer / _scaled_denominator(bkd, t, self._reflected(theta, u1), u2)

    def h_inverse(self, v: Array, u2: Array) -> Array:
        """
        Inverse of h-function (analytical closed form).

        u1 = -1/theta * log(1 + E),
        E = v*(e^{-theta} - 1) / (e^{-theta*u2}*(1-v) + v)

        For negative theta, and positive theta with ``E >= -1/2``, the
        formula as written (``log1p``; E is a product of factors, so it
        keeps the digits of small v). Where ``E < -1/2`` (large positive
        theta u1), ``1 + E`` would cancel; there
        ``theta u1 = log((1-v) e^{-theta u2} + v)
        - log((1-v) e^{-theta u2} + v e^{-theta})``, sums of positive
        terms, whose difference is at least log 2. v = 0 and 1 give 0
        and 1.

        Parameters
        ----------
        v : Array
            Target values in [0, 1]. Shape: (1, nsamples)
        u2 : Array
            Conditioning variable values. Shape: (1, nsamples)

        Returns
        -------
        Array
            Recovered u1 values. Shape: (1, nsamples)
        """
        self._validate_h_input(v, u2)
        bkd = self._bkd
        theta = self._theta()
        weighted = (1.0 - v) * bkd.exp(-theta * u2)
        e = v * bkd.expm1(-theta) / (weighted + v)
        direct = e >= -0.5
        # log1p sees 0 where unused: e rounds to -1 at large theta, and
        # log1p(-1) = -inf would send NaN into the gradient.
        from_log1p = -bkd.log1p(bkd.where(direct, e, 0.0)) / theta
        from_logs = (
            bkd.log(weighted + v) - bkd.log(weighted + v * bkd.exp(-theta))
        ) / theta
        inside = bkd.where(direct, from_log1p, from_logs)
        return bkd.where(v <= 0.0, 0.0, bkd.where(v >= 1.0, 1.0, inside))

    def sample(self, nsamples: int) -> Array:
        """
        Draw samples from the copula via h-function inverse.

        Parameters
        ----------
        nsamples : int
            Number of samples to generate.

        Returns
        -------
        Array
            Samples in (0,1)^2. Shape: (2, nsamples)
        """
        w = self._bkd.asarray(np.random.uniform(0.0, 1.0, (2, nsamples)))
        u1 = w[0:1, :]
        w2 = w[1:2, :]
        u2 = self.h_inverse(w2, u1)
        return self._bkd.concatenate([u1, u2], axis=0)

    def kendall_tau(self) -> Array:
        """
        Compute Kendall's tau = 1 - 4/theta * (1 - D_1(theta)).

        D_1(theta) is the first Debye function:
            D_1(theta) = (1/theta) * integral_0^theta t/(e^t - 1) dt

        As written, tau = 1 - (1 - theta/9 + ...) cancels for small
        theta. Since t/(e^t - 1) = 1 - t/2 + k(t) with
        ``k(t) = (t/2) coth(t/2) - 1``, it equals
        ``(4/theta^2) integral_0^theta k(t) dt`` exactly, and k (even,
        about t^2/12 near 0) is summed from its Bernoulli series below
        |t| = 1, so tau keeps its relative accuracy as theta -> 0.
        Computed via Gauss-Legendre quadrature.

        Returns
        -------
        Array
            Kendall's tau as a scalar Array.
        """
        bkd = self._bkd
        theta = self._theta()

        # Map GL nodes from [-1, 1] to [0, theta] (signed)
        # For negative theta this integrates from 0 to theta < 0
        half_t = theta / 2.0
        t = half_t * (self._gl_nodes + 1.0)  # (32,)

        # Each form sees only arguments where it is accurate and finite.
        small = bkd.abs(t) < 1.0
        t_small = bkd.where(small, t, 0.0)
        t_large = bkd.where(small, 1.0, t)
        t2 = t_small * t_small
        series = bkd.zeros_like(t2)
        for coefficient in reversed(_COTH_SERIES):
            series = (series + coefficient) * t2
        half_large = 0.5 * t_large
        direct = half_large / bkd.tanh(half_large) - 1.0
        k = bkd.where(small, series, direct)

        integral = bkd.sum(self._gl_weights * k) * half_t
        return 4.0 * integral / (theta * theta)

    def __repr__(self) -> str:
        """Return string representation."""
        theta_val = self._bkd.to_float(self._theta())
        return f"FrankCopula(theta={theta_val:.4f})"
