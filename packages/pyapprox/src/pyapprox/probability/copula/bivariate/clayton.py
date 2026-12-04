"""
Clayton copula.

The Clayton copula with parameter theta > 0 has CDF:
    C(u1, u2) = (u1^{-theta} + u2^{-theta} - 1)^{-1/theta}

The density is:
    c(u1, u2) = (1+theta) * (u1*u2)^{-(1+theta)}
                * (u1^{-theta} + u2^{-theta} - 1)^{-(2+1/theta)}

The parameter theta is stored as log(theta) via LogHyperParameter
for positivity-constrained optimization.

Everything is computed from ``a_i = -theta log u_i`` (so
``u_i^{-theta} = exp(a_i)``) in forms that neither overflow nor cancel,
so nothing is clipped. At ``u_i = 1`` (``a_i = 0``) the formulas are
exact; at ``u_i = 0`` the methods return their one-sided limits.
"""

import math
from typing import Generic, Tuple

import numpy as np

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameterList,
)
from pyapprox.util.hyperparameter.log_hyperparameter import (
    LogHyperParameter,
)


def _softplus(bkd: Backend[Array], x: Array) -> Array:
    """``log(1 + exp(x))`` without overflow."""
    return bkd.maximum(x, bkd.zeros_like(x)) + bkd.log1p(bkd.exp(-bkd.abs(x)))


def _logaddexp(bkd: Backend[Array], x: Array, y: Array) -> Array:
    """``log(exp(x) + exp(y))`` without overflow; ``x`` may be ``-inf``."""
    top = bkd.maximum(x, y)
    return top + bkd.log1p(bkd.exp(-bkd.abs(x - y)))


def _log1p_expm1_scaled(bkd: Backend[Array], a1: Array, a2: Array) -> Array:
    """``log(1 + expm1(a1) exp(-a2))`` for ``a1, a2 >= 0``.

    ``log A - a2`` with ``A = exp(a1) + exp(a2) - 1``. Below ``a1 = 1``
    the product is formed directly (no overflow, no cancellation);
    above, through ``softplus(a1 - a2 + log1p(-exp(-a1)))``. Each branch
    sees only inputs where it is finite.
    """
    small = a1 < 1.0
    a1_small = bkd.where(small, a1, bkd.zeros_like(a1))
    a1_large = bkd.where(small, bkd.ones_like(a1), a1)
    near = bkd.log1p(bkd.expm1(a1_small) * bkd.exp(-a2))
    far = _softplus(bkd, a1_large - a2 + bkd.log1p(-bkd.exp(-a1_large)))
    return bkd.where(small, near, far)


def _log_scores(bkd: Backend[Array], u: Array, theta: Array) -> Tuple[Array, Array]:
    """``a = -theta log u`` where ``u > 0`` (0 elsewhere), and ``u <= 0``."""
    at_zero = u <= 0.0
    safe = bkd.where(at_zero, bkd.ones_like(u), u)
    return -theta * bkd.log(safe), at_zero


class ClaytonCopula(Generic[Array]):
    """
    Clayton copula with parameter theta > 0.

    Exhibits lower tail dependence: lambda_L = 2^{-1/theta}.

    Parameters
    ----------
    theta : float
        Dependence parameter, must be > 0.
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, theta: float, bkd: Backend[Array]):
        if theta <= 0:
            raise ValueError(f"theta must be > 0, got {theta}")
        self._bkd = bkd
        self._hyp = LogHyperParameter(
            name="theta",
            nparams=1,
            user_values=bkd.asarray([theta]),
            user_bounds=(1e-6, 100.0),
            bkd=bkd,
        )
        self._hyp_list = HyperParameterList([self._hyp])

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
        """Recover theta = exp(stored log_theta)."""
        return self._hyp.exp_values()[0]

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

    def logpdf(self, u: Array) -> Array:
        """
        Evaluate the log copula density.

        log c = log(1+theta) - (1+theta)*(log u1 + log u2)
                - (2+1/theta)*log(u1^{-theta} + u2^{-theta} - 1)

        On an edge with a coordinate 0 the density tends to 0 (``-inf``);
        at the corner (0, 0) it has no limit, and the value is the limit
        along the diagonal, ``+inf``.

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
        a1, zero1 = _log_scores(bkd, u[0:1, :], theta)
        a2, zero2 = _log_scores(bkd, u[1:2, :], theta)

        log_a = a2 + _log1p_expm1_scaled(bkd, a1, a2)
        inside = (
            bkd.log1p(theta)
            + (1.0 + 1.0 / theta) * (a1 + a2)
            - (2.0 + 1.0 / theta) * log_a
        )
        at_end = bkd.where(zero1, bkd.where(zero2, math.inf, -math.inf), -math.inf)
        any_zero = bkd.where(zero1, True, zero2)
        return bkd.where(any_zero, at_end, inside)

    def h_function(self, u1: Array, u2: Array) -> Array:
        """
        Conditional CDF: h(u1|u2) = u2^{-(theta+1)} * A^{-(1+1/theta)}

        where A = u1^{-theta} + u2^{-theta} - 1, computed as
        ``exp(-(1 + 1/theta) log(1 + expm1(a1) exp(-a2)))``.

        At u1 = 0 it is 0; at u2 = 0 (u1 > 0) it is the limit 1.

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
        a1, zero1 = _log_scores(bkd, u1, theta)
        a2, zero2 = _log_scores(bkd, u2, theta)

        inside = bkd.exp(-(1.0 + 1.0 / theta) * _log1p_expm1_scaled(bkd, a1, a2))
        return bkd.where(zero1, 0.0, bkd.where(zero2, 1.0, inside))

    def h_inverse(self, v: Array, u2: Array) -> Array:
        """
        Inverse of h-function (analytical closed form).

        u1 = (( v^{-theta/(1+theta)} * u2^{-theta} - 1 ) * (-1) +
        u2^{-theta})^{-1/theta}

        Derived by solving h(u1, u2) = v for u1:
          v = u2^{-(theta+1)} * A^{-(1+1/theta)}
          => A = (v * u2^{theta+1})^{-theta/(theta+1)}
          => u1^{-theta} = A - u2^{-theta} + 1
          => u1 = (A - u2^{-theta} + 1)^{-1/theta}

        where A = u1^{-theta} + u2^{-theta} - 1.

        In log scores: with ``d = -theta/(1+theta) log v``,
        ``a1 = log(1 + expm1(d) exp(a2))``, formed directly where
        ``d + a2 < 1`` and as
        ``a2 + d + logaddexp(log(-expm1(-d)), -d - a2)`` elsewhere, so it
        neither overflows nor cancels; ``u1 = exp(-a1/theta)``.

        At v = 0 or 1 it is v; at u2 = 0 (v inside) it is the limit 0.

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
        a2, zero2 = _log_scores(bkd, u2, theta)
        v_end = bkd.where(v <= 0.0, True, v >= 1.0)
        v_safe = bkd.where(v_end, bkd.full_like(v, 0.5), v)
        d = -theta / (1.0 + theta) * bkd.log(v_safe)

        small = d + a2 < 1.0
        d_small = bkd.where(small, d, bkd.zeros_like(d))
        a2_small = bkd.where(small, a2, bkd.zeros_like(a2))
        d_large = bkd.where(small, bkd.ones_like(d), d)
        near = bkd.log1p(bkd.expm1(d_small) * bkd.exp(a2_small))
        far = (
            a2 + d_large + _logaddexp(bkd, bkd.log(-bkd.expm1(-d_large)), -d_large - a2)
        )
        a1 = bkd.where(small, near, far)

        inside = bkd.exp(-a1 / theta)
        return bkd.where(
            v_end, bkd.where(v <= 0.0, 0.0, 1.0), bkd.where(zero2, 0.0, inside)
        )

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
        Compute Kendall's tau = theta / (theta + 2).

        Returns
        -------
        Array
            Kendall's tau as a scalar Array.
        """
        theta = self._theta()
        return theta / (theta + 2.0)

    def __repr__(self) -> str:
        """Return string representation."""
        theta_val = self._bkd.to_float(self._theta())
        return f"ClaytonCopula(theta={theta_val:.4f})"
