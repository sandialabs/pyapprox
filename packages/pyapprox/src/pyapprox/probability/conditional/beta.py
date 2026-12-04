"""
Conditional Beta distribution.

Provides a conditional Beta distribution where the log-shape parameters
are functions of the conditioning variable.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Generic, Optional, Tuple

if TYPE_CHECKING:
    from pyapprox.probability.univariate.uniform import (
        UniformMarginal,
    )

import numpy as np

from pyapprox.functions.derivatives import JacobianFn
from pyapprox.functions.protocols.function import FunctionProtocol
from pyapprox.functions.protocols.objective import (
    ObjectiveProtocol,
)
from pyapprox.probability.conditional.protocols import (
    ComponentWithHypListProtocol,
    ComponentWithParamJacobianProtocol,
    ComponentWithSyncParamsProtocol,
)
from pyapprox.probability.univariate._incomplete_beta import (
    inverse_regularized_incomplete_beta,
    iterations_for_max_shape,
    log_beta,
)
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import HyperParameterList

if TYPE_CHECKING:
    from pyapprox.probability.univariate.beta import BetaMarginal


class ConditionalBeta(Generic[Array]):
    """
    Conditional Beta distribution.

    p(y | x) = Beta(y; exp(log_alpha_func(x)), exp(log_beta_func(x)))

    The log-shape parameters are used to ensure positivity of alpha and beta
    without constrained optimization.

    Parameters
    ----------
    log_alpha_func : callable
        Function mapping x to log(alpha). Must have:
        - __call__(x: Array) -> Array with shapes (nvars, n) -> (1, n)
        - nvars() -> int
        - nqoi() -> int (must be 1)
        Optionally: jacobian(x), jacobian_wrt_params(x), hyp_list()
    log_beta_func : callable
        Function mapping x to log(beta). Same interface as log_alpha_func.
    bkd : Backend[Array]
        Computational backend.
    lb : float, optional
        Lower bound of the support. Default is 0.0.
    ub : float, optional
        Upper bound of the support. Default is 1.0.
    max_shape : float, optional
        The largest alpha and beta ``reparameterize`` computes to full
        accuracy, as for ``BetaMarginal``: its quantile runs a fixed number
        of iterations (128 at the default 1000). The shapes come from the
        functions, so a larger one is not refused; it gives an inaccurate
        sample and gradient. Default is 1000.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> from pyapprox.surrogates.affine.expansions import BasisExpansion
    >>>
    >>> bkd = NumpyBkd()
    >>> # Create log_alpha and log_beta as polynomial expansions
    >>> log_alpha_func = BasisExpansion(basis, bkd, nqoi=1)
    >>> log_beta_func = BasisExpansion(basis, bkd, nqoi=1)
    >>>
    >>> cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd)
    >>> x = bkd.array([[0.5, 0.7]])  # Shape: (nvars=1, nsamples=2)
    >>> y = bkd.array([[0.3, 0.6]])  # Shape: (nqoi=1, nsamples=2), must be in (lb, ub)
    >>> log_probs = cond.logpdf(x, y)  # Shape: (1, 2)
    """

    def __init__(
        self,
        log_alpha_func: FunctionProtocol[Array],
        log_beta_func: FunctionProtocol[Array],
        bkd: Backend[Array],
        lb: float = 0.0,
        ub: float = 1.0,
        max_shape: float = 1000.0,
    ):
        self._log_alpha_func = log_alpha_func
        self._log_beta_func = log_beta_func
        self._bkd = bkd

        # Validate and store bounds (NOT hyperparameters - fixed values)
        if lb >= ub:
            raise ValueError(f"lb must be < ub, got lb={lb}, ub={ub}")
        self._lb = float(lb)
        self._ub = float(ub)
        self._scale = self._ub - self._lb
        self._log_scale = math.log(self._scale)

        # Validate that both functions have nqoi=1
        if log_alpha_func.nqoi() != 1:
            raise ValueError(
                f"log_alpha_func must have nqoi=1, got {log_alpha_func.nqoi()}"
            )
        if log_beta_func.nqoi() != 1:
            raise ValueError(
                f"log_beta_func must have nqoi=1, got {log_beta_func.nqoi()}"
            )
        # Validate same nvars
        if log_alpha_func.nvars() != log_beta_func.nvars():
            raise ValueError(
                f"log_alpha_func and log_beta_func must have same nvars, "
                f"got {log_alpha_func.nvars()} and {log_beta_func.nvars()}"
            )

        # The quantile's fixed iteration count (reparameterize)
        self._niterations = iterations_for_max_shape(max_shape)

        # Setup optional methods based on capabilities
        self._capture_component_capabilities()

    def _capture_component_capabilities(self) -> None:
        """Capture component capability once at construction.

        Absent capability is None (or a False predicate), never a
        missing attribute.
        """
        f1 = self._log_alpha_func
        f2 = self._log_beta_func

        self._hyp_list: Optional[HyperParameterList[Array]] = None
        if isinstance(f1, ComponentWithHypListProtocol) and isinstance(
            f2, ComponentWithHypListProtocol
        ):
            self._hyp_list = f1.hyp_list() + f2.hyp_list()

        self._log_alpha_jac: Optional[JacobianFn[Array]] = None
        self._log_beta_jac: Optional[JacobianFn[Array]] = None
        if isinstance(f1, ObjectiveProtocol) and isinstance(f2, ObjectiveProtocol):
            jac1 = f1.derivatives().jacobian
            jac2 = f2.derivatives().jacobian
            if jac1 is not None and jac2 is not None:
                self._log_alpha_jac = jac1
                self._log_beta_jac = jac2

        self._log_alpha_params: Optional[ComponentWithParamJacobianProtocol[Array]] = (
            None
        )
        self._log_beta_params: Optional[ComponentWithParamJacobianProtocol[Array]] = (
            None
        )
        if isinstance(f1, ComponentWithParamJacobianProtocol) and isinstance(
            f2, ComponentWithParamJacobianProtocol
        ):
            self._log_alpha_params = f1
            self._log_beta_params = f2

    def has_hyp_list(self) -> bool:
        """Whether both component functions expose hyperparameters."""
        return self._hyp_list is not None

    def has_logpdf_jacobian_wrt_x(self) -> bool:
        """Whether both component functions declare an input jacobian."""
        return self._log_alpha_jac is not None

    def has_logpdf_jacobian_wrt_params(self) -> bool:
        """Whether both component functions provide parameter jacobians."""
        return self._log_alpha_params is not None

    def hyp_list(self) -> HyperParameterList[Array]:
        """Return the combined hyperparameter list.

        Raises
        ------
        RuntimeError
            If not both component functions expose hyp_list().
        """
        if self._hyp_list is None:
            raise RuntimeError(
                "hyp_list is unavailable; check has_hyp_list before calling"
            )
        return self._hyp_list

    def nparams(self) -> int:
        """Return the total number of parameters.

        Raises
        ------
        RuntimeError
            If not both component functions expose hyp_list().
        """
        return int(self.hyp_list().nparams())

    def _sync_param_funcs(self) -> None:
        """Sync parameter functions from hyp_list values."""
        if isinstance(self._log_alpha_func, ComponentWithSyncParamsProtocol):
            self._log_alpha_func.sync_params()
        if isinstance(self._log_beta_func, ComponentWithSyncParamsProtocol):
            self._log_beta_func.sync_params()

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nvars(self) -> int:
        """Return the number of conditioning variables."""
        return self._log_alpha_func.nvars()

    def nqoi(self) -> int:
        """Return the number of output variables (always 1)."""
        return 1

    def lower(self) -> float:
        """Return the lower bound of the support."""
        return self._lb

    def upper(self) -> float:
        """Return the upper bound of the support."""
        return self._ub

    def bounds(self) -> Tuple[float, float]:
        """Return the support bounds (lb, ub)."""
        return (self._lb, self._ub)

    def _validate_inputs(self, x: Array, y: Array) -> None:
        """Validate input shapes."""
        if x.ndim != 2:
            raise ValueError(f"x must be 2D, got {x.ndim}D")
        if y.ndim != 2:
            raise ValueError(f"y must be 2D, got {y.ndim}D")
        if x.shape[0] != self.nvars():
            raise ValueError(
                f"x first dimension must be {self.nvars()}, got {x.shape[0]}"
            )
        if y.shape[0] != 1:
            raise ValueError(f"y first dimension must be 1, got {y.shape[0]}")
        if x.shape[1] != y.shape[1]:
            raise ValueError(
                f"x and y must have same number of samples, "
                f"got {x.shape[1]} and {y.shape[1]}"
            )

    def logpdf(self, x: Array, y: Array) -> Array:
        """
        Evaluate the log probability density function.

        Beta logpdf: (alpha-1)*log(y) + (beta-1)*log(1-y) - log(B(alpha,beta))
        where log(B(alpha,beta)) = gammaln(alpha) + gammaln(beta) - gammaln(alpha+beta)

        Parameters
        ----------
        x : Array
            Conditioning variable values. Shape: (nvars, nsamples)
        y : Array
            Output variable values. Shape: (1, nsamples). Must be in (lb, ub).

        Returns
        -------
        Array
            Log PDF values. Shape: (1, nsamples)
        """
        self._validate_inputs(x, y)
        self._sync_param_funcs()

        # Transform y from [lb, ub] to [0, 1]
        y_01 = (y - self._lb) / self._scale

        alpha = self._bkd.exp(self._log_alpha_func(x))  # (1, nsamples)
        beta = self._bkd.exp(self._log_beta_func(x))  # (1, nsamples)

        # xlogy takes the one-sided limits at y = lb and ub: the finite
        # value where an exponent is zero, +-inf otherwise. log B is formed
        # without cancelling large lgamma values. Include the Jacobian
        # correction -log(scale).
        return (
            self._bkd.xlogy(alpha - 1.0, y_01)
            + self._bkd.xlogy(beta - 1.0, 1.0 - y_01)
            - log_beta(alpha, beta, self._bkd)
            - self._log_scale
        )

    def rvs(self, x: Array) -> Array:
        """
        Generate random samples given conditioning variable.

        Parameters
        ----------
        x : Array
            Conditioning variable values. Shape: (nvars, nsamples)

        Returns
        -------
        Array
            Random samples. Shape: (1, nsamples). Values are in (lb, ub).
        """
        if x.ndim != 2:
            raise ValueError(f"x must be 2D, got {x.ndim}D")
        if x.shape[0] != self.nvars():
            raise ValueError(
                f"x first dimension must be {self.nvars()}, got {x.shape[0]}"
            )

        nsamples = x.shape[1]
        base = self._bkd.asarray(np.random.uniform(0.0, 1.0, (1, nsamples)))
        return self.reparameterize(x, base)

    def logpdf_jacobian_wrt_x(self, x: Array, y: Array) -> Array:
        """
        Compute Jacobian of log PDF w.r.t. conditioning variable x.

        Uses chain rule:
        d(logpdf)/dx = d(logpdf)/d(log_alpha) * d(log_alpha)/dx
                     + d(logpdf)/d(log_beta) * d(log_beta)/dx

        Parameters
        ----------
        x : Array
            Conditioning variable values. Shape: (nvars, 1)
        y : Array
            Output variable values. Shape: (1, 1). Must be in (lb, ub).

        Returns
        -------
        Array
            Jacobian. Shape: (1, nvars)
        """
        self._validate_inputs(x, y)
        log_alpha_jac = self._log_alpha_jac
        log_beta_jac = self._log_beta_jac
        if log_alpha_jac is None or log_beta_jac is None:
            raise RuntimeError(
                "logpdf_jacobian_wrt_x is unavailable; check "
                "has_logpdf_jacobian_wrt_x before calling"
            )

        # Transform y from [lb, ub] to [0, 1]
        y_01 = (y - self._lb) / self._scale

        log_alpha = self._log_alpha_func(x)  # (1, 1)
        log_beta = self._log_beta_func(x)  # (1, 1)
        alpha = self._bkd.exp(log_alpha)
        beta = self._bkd.exp(log_beta)

        log_y = self._bkd.log(y_01)
        log_1my = self._bkd.log(1.0 - y_01)

        # Digamma terms
        psi_alpha = self._bkd.digamma(alpha)
        psi_beta = self._bkd.digamma(beta)
        psi_sum = self._bkd.digamma(alpha + beta)

        # d(logpdf)/d(alpha) = log(y_01) - psi(alpha) + psi(alpha+beta)
        # d(logpdf)/d(log_alpha) = alpha * d(logpdf)/d(alpha)
        dlogpdf_dlogalpha = alpha * (log_y - psi_alpha + psi_sum)

        # d(logpdf)/d(beta) = log(1-y_01) - psi(beta) + psi(alpha+beta)
        # d(logpdf)/d(log_beta) = beta * d(logpdf)/d(beta)
        dlogpdf_dlogbeta = beta * (log_1my - psi_beta + psi_sum)

        # Get Jacobians of log_alpha and log_beta w.r.t. x
        # jacobian returns (nqoi, nvars) for single sample
        dlogalpha_dx = log_alpha_jac(x)  # (1, nvars)
        dlogbeta_dx = log_beta_jac(x)  # (1, nvars)

        # Chain rule (Jacobian correction from scale is constant, doesn't affect
        # derivative)
        result = dlogpdf_dlogalpha * dlogalpha_dx + dlogpdf_dlogbeta * dlogbeta_dx

        return result  # (1, nvars)

    def logpdf_jacobian_wrt_params(self, x: Array, y: Array) -> Array:
        """
        Compute Jacobian of log PDF w.r.t. active parameters.

        Uses chain rule to propagate gradients through parameter functions.

        Parameters
        ----------
        x : Array
            Conditioning variable values. Shape: (nvars, nsamples)
        y : Array
            Output variable values. Shape: (1, nsamples). Must be in (lb, ub).

        Returns
        -------
        Array
            Jacobian. Shape: (nsamples, nactive_params)
        """
        self._validate_inputs(x, y)
        log_alpha_params = self._log_alpha_params
        log_beta_params = self._log_beta_params
        if log_alpha_params is None or log_beta_params is None:
            raise RuntimeError(
                "logpdf_jacobian_wrt_params is unavailable; check "
                "has_logpdf_jacobian_wrt_params before calling"
            )

        # Transform y from [lb, ub] to [0, 1]
        y_01 = (y - self._lb) / self._scale

        nsamples = x.shape[1]
        log_alpha = self._log_alpha_func(x)  # (1, nsamples)
        log_beta = self._log_beta_func(x)  # (1, nsamples)
        alpha = self._bkd.exp(log_alpha)
        beta = self._bkd.exp(log_beta)

        log_y = self._bkd.log(y_01)
        log_1my = self._bkd.log(1.0 - y_01)

        # Digamma terms
        psi_alpha = self._bkd.digamma(alpha)
        psi_beta = self._bkd.digamma(beta)
        psi_sum = self._bkd.digamma(alpha + beta)

        # d(logpdf)/d(log_alpha) = alpha * (log(y_01) - psi(alpha) + psi(alpha+beta))
        dlogpdf_dlogalpha = alpha * (log_y - psi_alpha + psi_sum)

        # d(logpdf)/d(log_beta) = beta * (log(1-y_01) - psi(beta) + psi(alpha+beta))
        dlogpdf_dlogbeta = beta * (log_1my - psi_beta + psi_sum)

        # Get Jacobians of log_alpha and log_beta w.r.t. their params
        # jacobian_wrt_params returns (nsamples, nqoi, nactive_params_i)
        dlogalpha_dparams = log_alpha_params.jacobian_wrt_params(
            x
        )  # (nsamples, 1, n_alpha_params)
        dlogbeta_dparams = log_beta_params.jacobian_wrt_params(
            x
        )  # (nsamples, 1, n_beta_params)

        # Chain rule (Jacobian correction from scale is constant, doesn't affect
        # derivative)
        # dlogpdf_dlogalpha: (1, nsamples) -> need (nsamples, 1, 1) for broadcasting
        dlogpdf_dlogalpha_expanded = self._bkd.reshape(
            dlogpdf_dlogalpha.T, (nsamples, 1, 1)
        )
        jac_alpha_params = (
            dlogpdf_dlogalpha_expanded * dlogalpha_dparams
        )  # (nsamples, 1, n_alpha_params)

        dlogpdf_dlogbeta_expanded = self._bkd.reshape(
            dlogpdf_dlogbeta.T, (nsamples, 1, 1)
        )
        jac_beta_params = (
            dlogpdf_dlogbeta_expanded * dlogbeta_dparams
        )  # (nsamples, 1, n_beta_params)

        # Concatenate along parameter axis
        # Remove the nqoi=1 dimension for final output
        jac_alpha = jac_alpha_params[:, 0, :]  # (nsamples, n_alpha_params)
        jac_beta = jac_beta_params[:, 0, :]  # (nsamples, n_beta_params)

        return self._bkd.hstack([jac_alpha, jac_beta])  # (nsamples, nparams)

    def reparameterize(self, x: Array, base_samples: Array) -> Array:
        """Transform U(0,1) base samples via differentiable inverse CDF.

        The quantile ``BetaMarginal.invcdf`` uses, with per-sample shapes
        from the conditioning variable x: SciPy's value moved by one
        Halley step on the backend CDF, so the samples' first and second
        derivatives in the functions' parameters (and in x) are exact.
        ``base_samples`` of 0 and 1 give ``lb`` and ``ub``.

        Parameters
        ----------
        x : Array
            Conditioning variable values. Shape: (nvars, nsamples)
        base_samples : Array
            Uniform(0, 1) samples. Shape: (1, nsamples)

        Returns
        -------
        Array
            Reparameterized samples in [lb, ub]. Shape: (1, nsamples)
        """
        self._sync_param_funcs()
        alpha = self._bkd.exp(self._log_alpha_func(x))[0]  # (N,)
        beta_v = self._bkd.exp(self._log_beta_func(x))[0]  # (N,)
        standard = inverse_regularized_incomplete_beta(
            alpha, beta_v, base_samples[0], self._bkd, self._niterations
        )
        # Scale from [0, 1] to [lb, ub]
        return self._bkd.reshape(self._lb + standard * self._scale, (1, -1))

    def kl_divergence(self, x: Array, prior: "BetaMarginal[Array]") -> Array:
        """Compute KL(q(.|x) || prior) per sample.

        Parameters
        ----------
        x : Array
            Conditioning variable values. Shape: (nvars, nsamples)
        prior : BetaMarginal
            Prior distribution (unconditional).

        Returns
        -------
        Array
            Per-sample KL divergence. Shape: (1, nsamples)
        """
        self._sync_param_funcs()
        a1 = self._bkd.exp(self._log_alpha_func(x))  # (1, N)
        b1 = self._bkd.exp(self._log_beta_func(x))  # (1, N)
        a2 = prior.alpha()  # (1,)
        b2 = prior.beta()  # (1,)
        return (
            log_beta(a2, b2, self._bkd)
            - log_beta(a1, b1, self._bkd)
            + (a1 - a2) * self._bkd.digamma(a1)
            + (b1 - b2) * self._bkd.digamma(b1)
            + (a2 - a1 + b2 - b1) * self._bkd.digamma(a1 + b1)
        )

    def base_distribution(self) -> UniformMarginal[Array]:
        """Return the base distribution for reparameterization (Uniform(0,1))."""
        from pyapprox.probability.univariate.uniform import (
            UniformMarginal,
        )  # TODO: Does this have to be a lazy import to avoid loading optional deps

        return UniformMarginal(0.0, 1.0, self._bkd)

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"ConditionalBeta(nvars={self.nvars()}, nqoi={self.nqoi()}, "
            f"lb={self._lb}, ub={self._ub}, "
            f"log_alpha_func={self._log_alpha_func}, "
            f"log_beta_func={self._log_beta_func})"
        )
