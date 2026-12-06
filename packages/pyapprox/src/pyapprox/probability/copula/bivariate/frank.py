"""
Frank copula.

The Frank copula with parameter theta has CDF:
    C(u1, u2) = -1/theta * log(1 + (e^{-theta u1}-1)(e^{-theta u2}-1)
                / (e^{-theta}-1))

and is the independence copula at theta = 0, its limit. The parameter
is stored itself, bounded to [-THETA_MAX, THETA_MAX] (positive for
positive dependence, negative for negative dependence).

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

``t = |theta|`` has no derivative at 0, so for theta > -1 the methods
use the same G with theta itself in place of t and no reflection (its
terms are bounded there), divided through by theta: ``G / theta`` and
the other ratios that are 1 at 0 (``_small_argument``) are analytic
through theta = 0, where every method is the independence copula and
its derivative in theta is the right one. The reflection is used only
for theta <= -1, where the signed form would cancel.
"""

import math
from fractions import Fraction
from typing import Generic, Tuple

import numpy as np

from pyapprox.probability.copula.bivariate._small_argument import (
    exprel,
    log1p_ratio,
    sinhc,
)
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameter,
    HyperParameterList,
)

# Bound on |theta| (Kendall's tau 0.92).
THETA_MAX = 50.0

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


def _denominator_over_theta(
    bkd: Backend[Array], theta: Array, u1: Array, u2: Array
) -> Array:
    """``G(theta; u1, u2) / theta`` with theta factored out, for
    theta > -1 of either sign: 1/2 at theta = 0, analytic through it.

    ``2 sinh(theta/4) / theta = sinhc(theta/4) / 2`` and
    ``2 sinh(theta p/4) sinh(theta q/4) / theta
    = theta p q sinhc(theta p/4) sinhc(theta q/4) / 8``.
    """
    quarter = 0.25 * theta
    p = 1.0 - 2.0 * u2
    q = 2.0 * u1 - 1.0
    return 0.5 * sinhc(bkd, quarter) * bkd.cosh(0.5 * theta * (u1 - u2)) + bkd.exp(
        -quarter
    ) * (0.125 * theta * p * q) * sinhc(bkd, quarter * p) * sinhc(bkd, quarter * q)


class FrankCopula(Generic[Array]):
    """
    Frank copula with parameter -THETA_MAX <= theta <= THETA_MAX.

    No tail dependence (symmetric copula). theta = 0 is independence,
    exactly.

    Parameters
    ----------
    theta : float
        Dependence parameter, in [-THETA_MAX, THETA_MAX].
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, theta: float, bkd: Backend[Array]):
        if not -THETA_MAX <= theta <= THETA_MAX:
            raise ValueError(
                f"theta must be in [-{THETA_MAX}, {THETA_MAX}], got {theta}"
            )
        self._bkd = bkd
        self._hyp = HyperParameter(
            name="theta",
            nparams=1,
            values=bkd.asarray([theta]),
            bounds=(-THETA_MAX, THETA_MAX),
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

    def _forms(self) -> Tuple[Array, Array, Array]:
        """``(signed, theta_signed, t)``: whether theta > -1 (the signed
        form), theta where it is used (0 elsewhere), and ``t = -theta``
        for the reflected form (2 elsewhere), so neither form sees a
        parameter it is not built for."""
        bkd = self._bkd
        theta = self._theta()
        signed = theta > -1.0
        return signed, bkd.where(signed, theta, 0.0), bkd.where(signed, 2.0, -theta)

    def logpdf(self, u: Array) -> Array:
        """
        Evaluate the log copula density.

        c(u1,u2) = -theta*(e^{-theta}-1)*e^{-theta*(u1+u2)}
                   / ((e^{-theta}-1) + (e^{-theta*u1}-1)(e^{-theta*u2}-1))^2

        computed as ``t sinh(t/2) / (2 G^2)`` (module docstring); for
        theta > -1 as ``sinhc(theta/2) / (4 (G/theta)^2)``, 1 at
        theta = 0.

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
        signed, theta, t = self._forms()
        u1, u2 = u[0:1, :], u[1:2, :]
        near = bkd.log(0.25 * sinhc(bkd, 0.5 * theta)) - 2.0 * bkd.log(
            _denominator_over_theta(bkd, theta, u1, u2)
        )
        far = bkd.log(0.5 * t * bkd.sinh(0.5 * t)) - 2.0 * bkd.log(
            _scaled_denominator(bkd, t, 1.0 - u1, u2)
        )
        return bkd.where(signed, near, far)

    def h_function(self, u1: Array, u2: Array) -> Array:
        """
        Conditional CDF: h(u1|u2) = dC/du2.

        h(u1|u2) = e^{-theta u2} (e^{-theta u1} - 1)
                   / ((e^{-theta} - 1) + (e^{-theta u1} - 1)(e^{-theta u2} - 1))

        computed as ``exp(theta (1 - 2 u2) / 4) sinh(t u1 / 2) / G``
        (module docstring), which keeps its relative accuracy as u1 -> 0;
        for theta > -1 as
        ``exp(theta (1 - 2 u2) / 4) (u1/2) sinhc(theta u1 / 2) / (G/theta)``,
        u1 at theta = 0.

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
        signed, theta, t = self._forms()
        tilt = 1.0 - 2.0 * u2
        near = (
            bkd.exp(0.25 * theta * tilt)
            * (0.5 * u1)
            * sinhc(bkd, 0.5 * theta * u1)
            / _denominator_over_theta(bkd, theta, u1, u2)
        )
        far = (
            bkd.exp(-0.25 * t * tilt)
            * bkd.sinh(0.5 * t * u1)
            / _scaled_denominator(bkd, t, 1.0 - u1, u2)
        )
        return bkd.where(signed, near, far)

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
        terms, whose difference is at least log 2. In the log1p form
        theta is factored out (``-log1p(E)/theta
        = v exprel(-theta) / (e^{-theta u2}(1-v) + v) log1p_ratio(E)``),
        so it is analytic through theta = 0, where u1 = v. v = 0 and 1
        give 0 and 1.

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
        # log1p_ratio sees 0 where unused: e rounds to -1 at large theta,
        # and log1p(-1) = -inf would send NaN into the gradient.
        from_log1p = (
            v
            * exprel(bkd, -theta)
            / (weighted + v)
            * log1p_ratio(bkd, bkd.where(direct, e, 0.0))
        )
        # The log form is used only where theta u1 >= log 2, so theta > 0;
        # elsewhere it divides by 1.
        from_logs = (
            bkd.log(weighted + v) - bkd.log(weighted + v * bkd.exp(-theta))
        ) / bkd.where(direct, 1.0, theta)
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
        |t| = 1, so tau keeps its relative accuracy as theta -> 0. With
        ``k(t) = t^2 kappa(t)`` and the nodes ``t_i = theta (x_i + 1)/2``
        the 1/theta^2 cancels exactly:
        ``tau = (theta/2) sum_i w_i (x_i + 1)^2 kappa(t_i)``, 0 at
        theta = 0 with derivative 1/9 there. Computed via Gauss-Legendre
        quadrature.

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
        shifted = self._gl_nodes + 1.0
        t = half_t * shifted  # (32,)

        # kappa(t) = k(t) / t^2; each form sees only arguments where it is
        # accurate and finite.
        small = bkd.abs(t) < 1.0
        t_small = bkd.where(small, t, 0.0)
        t_large = bkd.where(small, 1.0, t)
        t2 = t_small * t_small
        series = bkd.zeros_like(t2)
        for coefficient in reversed(_COTH_SERIES):
            series = series * t2 + coefficient
        half_large = 0.5 * t_large
        direct = (half_large / bkd.tanh(half_large) - 1.0) / (t_large * t_large)
        kappa = bkd.where(small, series, direct)

        return half_t * bkd.sum(self._gl_weights * shifted * shifted * kappa)

    def __repr__(self) -> str:
        """Return string representation."""
        theta_val = self._bkd.to_float(self._theta())
        return f"FrankCopula(theta={theta_val:.4f})"
