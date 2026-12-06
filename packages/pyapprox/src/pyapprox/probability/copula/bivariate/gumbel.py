"""
Gumbel copula.

The Gumbel copula with parameter theta >= 1 has CDF:
    C(u1, u2) = exp(-A^{1/theta})
where A = (-log u1)^theta + (-log u2)^theta.

The parameter theta is stored itself, bounded to [1, THETA_MAX], so
independence (theta = 1) is a value it can take exactly.

Everything is computed from ``x_i = -log u_i`` and ``L_i = log x_i``:
``log A^{1/theta} = max(L) + log1p(exp(-theta |L1 - L2|)) / theta``
neither overflows nor underflows for any u in (0, 1). At u_i = 0 or 1
(x_i infinite or 0) the methods return their one-sided limits; the
density's corners (0, 0) and (1, 1), where it has no limit, take the
limit along the diagonal, ``+inf``.

The h-function inverse is closed form through the Wright omega
function ``omega`` (``omega + log omega = t``): with
``a = A^{1/theta}``, ``h(u1 | u2) = v`` is
``a + (theta - 1) log a = -c``, ``c = log v - x2 - (theta - 1) L2``, so
``a = (theta - 1) omega(t)``, ``t = -c / (theta - 1) - log(theta - 1)``,
and ``x1 = a (1 - (x2 / a)^theta)^{1/theta}``. ``omega`` is SciPy's
``wrightomega`` on the host (torch and JAX have none), a constant moved
by one Halley step on ``omega + log omega - t`` in backend operations,
so autodiff gives exact first and second derivatives in v, u2 and
theta.
"""

import math
from typing import Generic, Tuple

import numpy as np
import scipy.special

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameter,
    HyperParameterList,
)

# Upper bound on theta (Kendall's tau 0.99).
THETA_MAX = 100.0


def _log_scores(bkd: Backend[Array], u: Array) -> Tuple[Array, Array, Array, Array]:
    """``(x, log x)`` with ``x = -log u``, on 1/2 where ``u`` is 0 or 1,
    and the masks ``u <= 0`` and ``u >= 1``."""
    at_zero = u <= 0.0
    at_one = u >= 1.0
    safe = bkd.where(at_zero | at_one, 0.5, u)
    x = -bkd.log(safe)
    return x, bkd.log(x), at_zero, at_one


def _norm(
    bkd: Backend[Array], x1: Array, l1: Array, x2: Array, l2: Array, theta: Array
) -> Tuple[Array, Array, Array]:
    """``(log a, x1 + x2 - a, x2 - a)`` for
    ``a = (x1^theta + x2^theta)^{1/theta}``.

    With ``s = log(a / max x) = log1p((min x / max x)^theta) / theta`` in
    [0, log 2], ``x1 + x2 - a = min x - max x expm1(s)`` and ``x2 - a``
    is ``-max x expm1(s)`` when x2 is the larger, else
    ``-(x1 - x2) - x1 expm1(s)``, so none rounds ``a`` itself (eps x at
    large x): at theta = 1, ``x1 + x2 - a`` is 0 to the rounding of
    ``min x``.
    """
    first_top = l1 >= l2
    x_top = bkd.where(first_top, x1, x2)
    x_low = bkd.where(first_top, x2, x1)
    s = bkd.log1p(bkd.exp(-theta * bkd.abs(l1 - l2))) / theta
    over = x_top * bkd.expm1(s)
    second_minus_a = bkd.where(first_top, -(x1 - x2) - over, -over)
    return bkd.maximum(l1, l2) + s, x_low - over, second_minus_a


class GumbelCopula(Generic[Array]):
    """
    Gumbel copula with parameter 1 <= theta <= THETA_MAX.

    Exhibits upper tail dependence: lambda_U = 2 - 2^{1/theta}.
    theta = 1 corresponds to independence, exactly.

    Parameters
    ----------
    theta : float
        Dependence parameter, in [1, THETA_MAX].
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, theta: float, bkd: Backend[Array]):
        if not 1.0 <= theta <= THETA_MAX:
            raise ValueError(f"theta must be in [1, {THETA_MAX}], got {theta}")
        self._bkd = bkd
        self._hyp = HyperParameter(
            name="theta",
            nparams=1,
            values=bkd.asarray([theta]),
            bounds=(1.0, THETA_MAX),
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

    def logpdf(self, u: Array) -> Array:
        """
        Evaluate the log copula density.

        log c(u1,u2) = log C(u1,u2) - log(u1) - log(u2)
                       + (theta-1)*(log(-log u1) + log(-log u2))
                       + (2/theta - 2)*log(A)
                       + log(1 + (theta-1)*A^{-1/theta})
                       - A^{1/theta}   [absorbed in log C]

        Using the standard formula:
        c = C/(u1*u2) * A^{2/theta-2} * ((-log u1)(-log u2))^{theta-1}
            * (1 + (theta-1)*A^{-1/theta})

        With ``a = A^{1/theta}`` this is
        ``x1 + x2 - a + (theta - 1)(L1 + L2 - 2 log a)
        + log1p((theta - 1) / a)``.

        For theta > 1 the density tends to 0 (``-inf``) on every edge;
        at the corners (0, 0) and (1, 1) it has no limit, and the value
        is the limit along the diagonal, ``+inf``. At theta = 1 it is 0
        everywhere (independence).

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
        x1, l1, zero1, one1 = _log_scores(bkd, u[0:1, :])
        x2, l2, zero2, one2 = _log_scores(bkd, u[1:2, :])

        log_a, sum_minus_a, _ = _norm(bkd, x1, l1, x2, l2, theta)
        inside = (
            sum_minus_a
            + (theta - 1.0) * (l1 + l2 - 2.0 * log_a)
            + bkd.log1p((theta - 1.0) * bkd.exp(-log_a))
        )
        corner = (zero1 & zero2) | (one1 & one2)
        dependent_end = bkd.where(corner, math.inf, -math.inf)
        at_end = bkd.where(theta > 1.0, dependent_end, 0.0)
        return bkd.where(zero1 | one1 | zero2 | one2, at_end, inside)

    def h_function(self, u1: Array, u2: Array) -> Array:
        """
        Conditional CDF: h(u1|u2) = dC/du2.

        h(u1|u2) = C(u1,u2) / u2 * (-log u2)^{theta-1} * A^{1/theta - 1}

        computed as ``exp(x2 - a + (theta - 1)(L2 - log a))``.

        At u1 = 0 it is 0 and at u1 = 1 it is 1. For theta > 1, at
        u2 = 0 (u1 inside) it is the limit 1 and at u2 = 1 the limit 0;
        at theta = 1 it is u1 there.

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
        x1, l1, zero1, one1 = _log_scores(bkd, u1)
        x2, l2, zero2, one2 = _log_scores(bkd, u2)

        log_a, _, x2_minus_a = _norm(bkd, x1, l1, x2, l2, theta)
        inside = bkd.exp(x2_minus_a + (theta - 1.0) * (l2 - log_a))
        dependent = theta > 1.0
        on_zero = bkd.where(dependent, 1.0, u1)
        on_one = bkd.where(dependent, 0.0, u1)
        result = bkd.where(zero2, on_zero, bkd.where(one2, on_one, inside))
        return bkd.where(zero1, 0.0, bkd.where(one1, 1.0, result))

    def h_inverse(self, v: Array, u2: Array) -> Array:
        """
        Inverse of h-function, closed form through the Wright omega
        function (module docstring).

        Finds u1 such that h(u1, u2) = v. SciPy's ``wrightomega`` value
        is a constant moved by one Halley step on
        ``g(omega) = omega + log omega - t`` (``g' = 1 + 1/omega``,
        ``g''/g' = -1/(omega (1 + omega))``), so the derivatives in v,
        u2 and theta are exact to second order. Where rounding leaves
        ``a`` at or below ``x2`` (u1 far above u2 at large theta, where h
        hardly depends on u1) it returns the limit u1 = 1.

        v = 0 and 1 give 0 and 1. For theta > 1, at u2 = 0 (v inside) it
        is the limit 0 and at u2 = 1 the limit 1. At theta = 1 it is v.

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
        x2, l2, zero2, one2 = _log_scores(bkd, u2)
        v_low = v <= 0.0
        v_high = v >= 1.0
        v_safe = bkd.where(v_low | v_high, 0.5, v)
        dependent = theta > 1.0
        # theta = 1 divides by theta - 1 below; its result is replaced.
        theta_safe = bkd.where(dependent, theta, 2.0)
        excess = theta_safe - 1.0

        c = bkd.log(v_safe) - x2 - excess * l2
        t = -c / excess - bkd.log(excess)
        omega0 = bkd.host_call(scipy.special.wrightomega, t)
        step = (omega0 + bkd.log(omega0) - t) * omega0 / (1.0 + omega0)
        curvature = -1.0 / (omega0 * (1.0 + omega0))
        omega = omega0 - step - 0.5 * curvature * step * step

        # x1 = a (1 - (x2/a)^theta)^{1/theta}, y = theta log(a / x2): a
        # factor near 1 times a, so the absolute error of x1, which is the
        # relative error of u1 = exp(-x1), stays near eps x1 (forming
        # exp(log x1) would add eps x1 |log x1|).
        a = excess * omega
        y = theta_safe * (bkd.log(a) - l2)
        above = y > 0.0
        y_safe = bkd.where(above, y, 1.0)
        x1 = a * bkd.exp(bkd.log1p(-bkd.exp(-y_safe)) / theta_safe)
        dependent_u1 = bkd.where(above, bkd.exp(-x1), 1.0)
        on_zero = bkd.where(dependent, 0.0, v)
        on_one = bkd.where(dependent, 1.0, v)
        inside = bkd.where(dependent, dependent_u1, v)
        result = bkd.where(zero2, on_zero, bkd.where(one2, on_one, inside))
        return bkd.where(v_low, 0.0, bkd.where(v_high, 1.0, result))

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
        Compute Kendall's tau = 1 - 1/theta.

        Returns
        -------
        Array
            Kendall's tau as a scalar Array.
        """
        theta = self._theta()
        return 1.0 - 1.0 / theta

    def __repr__(self) -> str:
        """Return string representation."""
        theta_val = self._bkd.to_float(self._theta())
        return f"GumbelCopula(theta={theta_val:.4f})"
