"""
Gamma univariate distribution.

Provides an analytically-defined Gamma distribution that implements
MarginalWithJacobianProtocol with full autograd support.
"""

import math
from typing import Any, Generic, Optional, Tuple

import numpy as np

from pyapprox.linalg.rootfinding.newton import (
    NewtonSolver,
)
from pyapprox.probability.univariate._incomplete_gamma import (
    iterations_for_max_shape,
    regularized_lower_gamma,
)
from pyapprox.probability.univariate._support_ends import (
    log_slope_limit,
    power_log,
    slope_limit,
)
from pyapprox.probability.univariate.beta import _boundary_split
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.hyperparameter import (
    HyperParameterList,
    LogHyperParameter,
)


class _GammaCDFNewtonResidual(Generic[Array]):
    """Newton residual for computing Gamma inverse CDF."""

    def __init__(self, marginal: "GammaMarginal[Array]") -> None:
        self._marginal = marginal
        self._bkd = marginal.bkd()
        self._usamples: Optional[Array] = None

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def set_usamples(self, usamples: Array) -> None:
        """Set the target probability values."""
        if usamples.ndim != 1:
            raise ValueError("usamples must be 1D array")
        self._usamples = usamples

    def __call__(self, iterate: Array) -> Array:
        """Compute residual: CDF(x) - p."""
        if self._usamples is None:
            raise RuntimeError("set_usamples must be called before the residual")
        # Convert 1D iterate to 2D for marginal.cdf
        iterate_2d = self._bkd.reshape(iterate, (1, -1))
        cdf_vals = self._marginal.cdf(iterate_2d)
        return cdf_vals[0] - self._usamples

    def linsolve(self, iterate: Array, res: Array) -> Array:
        """Solve J * delta = res where J = diag(pdf(x))."""
        # CDF jacobian is pdf, so linsolve is res / pdf
        iterate_2d = self._bkd.reshape(iterate, (1, -1))
        pdf_vals = self._marginal(iterate_2d)
        return res / pdf_vals[0]

    def is_one_step_solvable(self) -> bool:
        return False


class GammaMarginal(Generic[Array]):
    """
    Gamma distribution on [0, infinity) with autograd support.

    Implements MarginalWithJacobianProtocol with analytical formulas for
    PDF and logpdf. The CDF is the regularized incomplete gamma function
    computed in backend operations (series and continued fraction), exact
    to rounding, so its derivatives in the sample and in both parameters,
    of every order, come from automatic differentiation; the NumPy
    backend gets values only. For speed without derivatives use
    ``ScipyContinuousMarginal(scipy.stats.gamma(...), bkd)``.

    The Gamma distribution has PDF:
        f(x; k, theta) = x^{k-1} * exp(-x/theta) / (theta^k * Gamma(k))

    where k is the shape parameter and theta is the scale parameter.

    Parameters
    ----------
    shape : float or Array
        Shape parameter k (0 < k <= max_shape). Can be Array for autograd
        w.r.t. parameters.
    scale : float or Array, optional
        Scale parameter theta (theta > 0). Default is 1.0.
    bkd : Backend[Array]
        The backend to use for computations.
    max_shape : float, optional
        The largest shape the CDF computes to full accuracy, and the
        upper bound of the shape hyperparameter. The CDF's cost grows
        like ``sqrt(max_shape)`` (a fixed number of iterations, so it
        never waits on the device): 148 iterations at the default 100,
        365 at 1000. A shape set above it through the hyperparameters
        gives an inaccurate CDF. Default is 100.

    Examples
    --------
    >>> import numpy as np
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> dist = GammaMarginal(shape=2.0, scale=1.0, bkd=bkd)
    >>> samples = np.array([[0.5, 1.0, 2.0]])  # Shape: (1, 3)
    >>> pdf_vals = dist(samples)  # PDF values, shape: (1, 3)
    >>> cdf_vals = dist.cdf(samples)  # CDF values, shape: (1, 3)
    """

    def __init__(
        self,
        shape: float,
        scale: float = 1.0,
        bkd: Optional[Backend[Array]] = None,
        max_shape: float = 100.0,
    ):
        if bkd is None:
            raise ValueError("bkd must be provided")

        self._bkd: Backend[Array] = bkd

        # Store parameters - convert to floats for validation
        shape_val = float(shape)
        scale_val = float(scale)

        if shape_val <= 0:
            raise ValueError(f"shape must be positive, got {shape_val}")
        if scale_val <= 0:
            raise ValueError(f"scale must be positive, got {scale_val}")
        if shape_val > max_shape:
            raise ValueError(
                f"shape {shape_val} exceeds max_shape {max_shape}; raise "
                "max_shape (the CDF's cost grows like its square root)"
            )
        self._niterations = iterations_for_max_shape(max_shape)

        # Create hyperparameter list for parameter optimization
        # Both parameters are positive, so use log transform
        self._shape_hyp = LogHyperParameter(
            name="shape",
            nparams=1,
            user_values=shape_val,
            user_bounds=(1e-10, max_shape),
            bkd=bkd,
        )
        self._scale_hyp = LogHyperParameter(
            name="scale",
            nparams=1,
            user_values=scale_val,
            user_bounds=(1e-10, 1e10),
            bkd=bkd,
        )
        self._hyp_list = HyperParameterList([self._shape_hyp, self._scale_hyp])

        # Newton solver for the inverse CDF: one step from SciPy's quantile
        # (only 1 iteration since the initial guess is good). This allows
        # autograd to differentiate through the Newton step.
        self._newton_residual = _GammaCDFNewtonResidual(self)
        self._newton_solver = NewtonSolver(self._newton_residual)
        self._newton_solver.set_options(
            maxiters=1,
            verbosity=0,
            atol=10.0,  # Large tolerance since we only do 1 iteration
            rtol=10.0,
        )

        # Store scipy distribution for initial guess and rvs
        from scipy import stats

        self._scipy_rv = stats.gamma(shape_val, scale=scale_val)

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        return self._bkd

    def hyp_list(self) -> HyperParameterList[Array]:
        """Return the hyperparameter list for parameter optimization."""
        return self._hyp_list

    def nparams(self) -> int:
        """Return the number of distribution parameters (shape and scale)."""
        return self._hyp_list.nparams()

    def _get_shape(self) -> Array:
        """Get shape as array (preserves autograd graph)."""
        return self._shape_hyp.exp_values()[0]

    def _get_scale(self) -> Array:
        """Get scale as array (preserves autograd graph)."""
        return self._scale_hyp.exp_values()[0]

    def _get_rate(self) -> Array:
        """Get rate (1/scale) as array (preserves autograd graph)."""
        return 1.0 / self._get_scale()

    def _validate_input(self, samples: Array) -> Array:
        """Validate that input is 2D with shape (1, nsamples)."""
        if samples.ndim != 2:
            raise ValueError(
                f"Expected 2D array with shape (1, nsamples), got {samples.ndim}D"
            )
        if samples.shape[0] != 1:
            raise ValueError(
                f"Univariate distribution expects shape (1, nsamples), "
                f"got {samples.shape}"
            )
        return samples[0]  # Return 1D for internal computation

    def nvars(self) -> int:
        """Return the number of variables (always 1 for univariate)."""
        return 1

    def shape(self) -> Array:
        """Return the shape parameter, shape ``(1,)``.

        The value keeps the autograd graph of the hyperparameters.
        """
        return self._shape_hyp.exp_values()

    def scale(self) -> Array:
        """Return the scale parameter, shape ``(1,)``.

        The value keeps the autograd graph of the hyperparameters.
        """
        return self._scale_hyp.exp_values()

    def rate(self) -> Array:
        """Return the rate parameter (1/scale), shape ``(1,)``.

        The value keeps the autograd graph of the hyperparameters.
        """
        return 1.0 / self.scale()

    def pdf(self, samples: Array) -> Array:
        """
        Evaluate the probability density function (PDF).

        Parameters
        ----------
        samples : Array
            Points at which to evaluate the PDF. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            The evaluated PDF values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        return self._bkd.exp(self.logpdf(samples))

    def __call__(self, samples: Array) -> Array:
        """Evaluate the PDF (alias for pdf())."""
        return self.pdf(samples)

    def logpdf(self, samples: Array) -> Array:
        """
        Evaluate the log probability density function.

        Parameters
        ----------
        samples : Array
            Points at which to evaluate the log PDF. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            The evaluated log PDF values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        below, at_zero, safe = self._split_support(self._validate_input(samples))
        shape = self._get_shape()
        rate = self._get_rate()
        # log f(x) = k*log(rate) - gammaln(k) + (k-1)*log(x) - rate*x
        power = power_log(self._bkd, shape - 1.0, safe, at_zero)
        result = self._log_const() + power - rate * safe
        result = self._bkd.where(below, -math.inf, result)
        return self._bkd.reshape(result, (1, -1))

    def _log_const(self) -> Array:
        """``k log(rate) - gammaln(k)``, the log of the density's prefactor."""
        shape = self._get_shape()
        return shape * self._bkd.log(self._get_rate()) - self._bkd.gammaln(shape)

    def _split_support(self, samples_1d: Array) -> Tuple[Array, Array, Array]:
        """Points below the support, points at its end, and safe inputs.

        The support is ``x >= 0``. Below it every formula here is
        meaningless -- a logarithm of a negative number, an integral
        taken backwards -- so those points are evaluated at ``x = 1``
        instead and their results replaced. Evaluating them as given and
        masking afterwards would still leave the NaN in the autograd graph,
        where it poisons the gradients of every other point. Points at
        ``x = 0`` stay in the safe inputs; each formula takes its
        one-sided limit there (:mod:`._support_ends`).
        """
        below = samples_1d < 0.0
        at_zero = self._bkd.equal(samples_1d, 0.0)
        safe = self._bkd.where(below, 1.0, samples_1d)
        return below, at_zero, safe

    def cdf(self, samples: Array) -> Array:
        """
        Evaluate the cumulative distribution function.

        The regularized incomplete gamma function ``P(shape, x / scale)``
        in backend operations: exact to rounding for shapes up to
        ``max_shape``, and differentiable in the samples and both
        parameters by autodiff.

        Parameters
        ----------
        samples : Array
            Points at which to evaluate the CDF. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            CDF values in [0, 1]. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        samples_1d = self._validate_input(samples)
        # Zero at and below the origin, for every shape; evaluated at x = 1
        # there, so the discarded branch's log(x) puts no NaN in the gradient.
        nonpositive = samples_1d <= 0.0
        safe = self._bkd.where(nonpositive, 1.0, samples_1d)
        probability = regularized_lower_gamma(
            self._get_shape(), self._get_rate() * safe, self._bkd, self._niterations
        )
        result = self._bkd.where(nonpositive, 0.0, probability)
        return self._bkd.reshape(result, (1, -1))

    def invcdf(self, probs: Array) -> Array:
        """
        Evaluate the inverse CDF (quantile function).

        Uses Newton iteration with scipy for initial guess.
        Autograd-compatible through the Newton step.

        Parameters
        ----------
        probs : Array
            Probability values in [0, 1]. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Quantile values in [0, infinity). Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        probs_1d = self._validate_input(probs)

        # Handle boundary cases
        idx0, idx1, jdx = _boundary_split(probs_1d, self._bkd)

        # Initialize result
        result = self._bkd.zeros_like(probs_1d)

        if len(idx0) > 0:
            result = self._set_indices(result, idx0, 0.0)
        if len(idx1) > 0:
            result = self._set_indices(result, idx1, float("inf"))

        if len(jdx) == 0:
            return self._bkd.reshape(result, (1, -1))

        # Get scipy initial guess
        probs_np = self._bkd.to_numpy(probs_1d[jdx])
        from scipy import stats

        scipy_rv = stats.gamma(
            self._bkd.to_float(self.shape()), scale=self._bkd.to_float(self.scale())
        )
        init_guess = self._bkd.asarray(scipy_rv.ppf(probs_np))

        # Newton iteration (1 step for autograd)
        self._newton_residual.set_usamples(probs_1d[jdx])
        quantiles = self._newton_solver.solve(init_guess)

        # Update result at interior indices
        for ii, idx in enumerate(self._bkd.to_numpy(jdx)):
            result = self._set_index(result, int(idx), quantiles[ii])

        return self._bkd.reshape(result, (1, -1))

    def _set_indices(self, arr: Array, indices: Array, value: float) -> Array:
        """Set values at indices (helper for in-place modification)."""
        arr_np = self._bkd.to_numpy(arr).copy()
        indices_np = self._bkd.to_numpy(indices)
        arr_np[indices_np] = value
        return self._bkd.asarray(arr_np)

    def _set_index(self, arr: Array, idx: int, value: Any) -> Array:
        """Set value at single index."""
        arr_np = self._bkd.to_numpy(arr).copy()
        arr_np[idx] = self._bkd.to_float(self._bkd.atleast_1d(value)[0])
        return self._bkd.asarray(arr_np)

    # Alias for compatibility
    ppf = invcdf

    def invcdf_jacobian(self, probs: Array) -> Array:
        """
        Compute Jacobian of inverse CDF.

        d(F^{-1})/dp = 1 / pdf(F^{-1}(p))

        Parameters
        ----------
        probs : Array
            Probability values in [0, 1]. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Jacobian values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        # Validation done by invcdf and __call__
        self._validate_input(probs)
        samples = self.invcdf(probs)
        pdf_vals = self(samples)
        return 1.0 / pdf_vals

    def rvs(self, nsamples: int, *, rng: Optional[np.random.Generator] = None) -> Array:
        """
        Generate random samples from the distribution.

        Parameters
        ----------
        nsamples : int
            Number of samples to generate.
        rng : numpy.random.Generator, optional
            The source of randomness; numpy's global state if omitted.

        Returns
        -------
        Array
            Random samples. Shape: (1, nsamples) for protocol compliance.
        """
        shape = self._bkd.to_float(self.shape())
        scale = self._bkd.to_float(self.scale())
        if rng is None:
            samples = np.random.gamma(shape, scale, nsamples)
        else:
            samples = rng.gamma(shape, scale, nsamples)
        return self._bkd.reshape(self._bkd.asarray(samples), (1, nsamples))

    def mean_value(self) -> float:
        """
        Return the mean of the distribution.

        mean = shape * scale

        Returns
        -------
        float
            Mean value.
        """
        return self._bkd.to_float(self.shape()) * self._bkd.to_float(self.scale())

    def variance(self) -> float:
        """
        Return the variance of the distribution.

        variance = shape * scale^2

        Returns
        -------
        float
            Variance value.
        """
        return self._bkd.to_float(self.shape()) * self._bkd.to_float(self.scale()) ** 2

    def std(self) -> float:
        """
        Return the standard deviation.

        Returns
        -------
        float
            Standard deviation.
        """
        return math.sqrt(self.variance())

    def is_bounded(self) -> bool:
        """
        Check if the distribution is bounded.

        Returns
        -------
        bool
            False for Gamma (unbounded on right).
        """
        return False

    def bounds(self) -> Tuple[float, float]:
        """
        Return the support bounds.

        Returns
        -------
        Tuple[float, float]
            Lower and upper bounds (0, infinity).
        """
        return (0.0, float("inf"))

    def interval(self, alpha: float) -> Array:
        """
        Compute the interval with given probability content.

        Parameters
        ----------
        alpha : float
            Probability content of the interval (0 < alpha < 1).

        Returns
        -------
        Array
            Interval [lower, upper] such that P(lower < X < upper) = alpha.
            Shape: (1, 2)
        """
        eps = (1.0 - alpha) / 2.0
        probs_2d = self._bkd.array([[eps, 1.0 - eps]])  # Shape: (1, 2)
        return self.invcdf(probs_2d)

    def logpdf_jacobian(self, samples: Array) -> Array:
        """
        Compute the Jacobian of the log PDF w.r.t. samples.

        d/dx log f(x) = (k-1)/x - rate

        Parameters
        ----------
        samples : Array
            Points at which to compute the Jacobian. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Jacobian values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        below, at_zero, safe = self._split_support(self._validate_input(samples))
        shape = self._get_shape()
        rate = self._get_rate()
        interior = self._bkd.where(at_zero, 1.0, safe)
        grad = (shape - 1.0) / interior - rate
        # The one-sided limit at x = 0
        grad = self._bkd.where(
            at_zero, log_slope_limit(self._bkd, shape - 1.0, -rate), grad
        )
        # Constant (-inf) below the support, so its derivative is zero.
        grad = self._bkd.where(below, 0.0, grad)
        return self._bkd.reshape(grad, (1, -1))

    def pdf_jacobian(self, samples: Array) -> Array:
        """
        Compute the Jacobian of the PDF.

        Parameters
        ----------
        samples : Array
            Points at which to compute the Jacobian. Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Jacobian values. Shape: (1, nsamples)

        Raises
        ------
        ValueError
            If input is not 2D or has wrong first dimension
        """
        # Validation done by __call__ and logpdf_jacobian
        pdf_vals = self(samples)
        logpdf_jac = self.logpdf_jacobian(samples)
        # At x = 0 the product is 0 * inf for shape > 1: take the limit of
        # f' = C x^(k-2) e^(-rate x) (k - 1 - rate x) instead.
        at_zero = self._bkd.equal(samples, 0.0)
        # Mask both factors before multiplying, so no 0 * inf is formed
        # (it would reach the gradient through the discarded branch)
        interior = self._bkd.where(at_zero, 0.0, pdf_vals) * self._bkd.where(
            at_zero, 0.0, logpdf_jac
        )
        limit = slope_limit(
            self._bkd,
            self._get_shape() - 1.0,
            self._bkd.exp(self._log_const()),
            -self._get_rate(),
        )
        return self._bkd.where(at_zero, limit, interior)

    def logpdf_jacobian_wrt_params(self, samples: Array) -> Array:
        """
        Compute the Jacobian of log PDF w.r.t. distribution parameters.

        For Gamma(shape=k, scale=theta), log PDF is:
        logpdf = (k-1)*log(x) - x/theta - k*log(theta) - gammaln(k)

        Derivatives in log-space (optimizer sees log_shape, log_scale):
        d(logpdf)/d(log_shape) = shape * (log(x) - log(scale) - psi(shape))
        d(logpdf)/d(log_scale) = -shape + x/scale

        Parameters
        ----------
        samples : Array
            Points at which to compute the Jacobian.
            Shape: (1, nsamples) - must be 2D

        Returns
        -------
        Array
            Jacobian matrix with shape (nsamples, nparams).
            Column 0: d(logpdf)/d(log_shape)
            Column 1: d(logpdf)/d(log_scale)
        """
        below, at_zero, samples_1d = self._split_support(self._validate_input(samples))
        shape = self._get_shape()
        scale = self._get_scale()

        # log(0) = -inf at x = 0, without evaluating it
        log_x = self._bkd.where(
            at_zero, -math.inf, self._bkd.log(self._bkd.where(at_zero, 1.0, samples_1d))
        )
        log_scale = self._bkd.log(scale)

        # Digamma term
        psi_shape = self._bkd.digamma(shape)

        # d(logpdf)/d(shape) = log(x) - log(scale) - psi(shape)
        # d(logpdf)/d(log_shape) = shape * d(logpdf)/d(shape)
        d_log_shape = shape * (log_x - log_scale - psi_shape)

        # d(logpdf)/d(scale) = -shape/scale + x/scale^2
        # d(logpdf)/d(log_scale) = scale * d(logpdf)/d(scale) = -shape + x/scale
        d_log_scale = -shape + samples_1d / scale

        # The log PDF is -inf below the support whatever the parameters.
        d_log_shape = self._bkd.where(below, 0.0, d_log_shape)
        d_log_scale = self._bkd.where(below, 0.0, d_log_scale)

        # Stack columns: shape (nsamples, 2)
        return self._bkd.stack([d_log_shape, d_log_scale], axis=1)

    def base_distribution(self) -> Any:
        """Return the base distribution for reparameterization (Uniform(0,1))."""
        from pyapprox.probability.univariate.uniform import UniformMarginal

        return UniformMarginal(0.0, 1.0, self._bkd)

    def reparameterize(self, base_samples: Array) -> Array:
        """Transform Uniform(0,1) base samples to samples from this distribution.

        Parameters
        ----------
        base_samples : Array
            Samples from U(0,1), shape ``(1, nsamples)``.

        Returns
        -------
        Array
            Samples from this distribution, shape ``(1, nsamples)``.
        """
        return self.invcdf(base_samples)

    def __eq__(self, other: Any) -> bool:
        """Check equality with another GammaMarginal."""
        if not isinstance(other, GammaMarginal):
            return False
        bkd = self._bkd
        return bkd.to_float(self.shape()) == bkd.to_float(
            other.shape()
        ) and bkd.to_float(self.scale()) == bkd.to_float(other.scale())

    def __repr__(self) -> str:
        """Return string representation."""
        shape = self._bkd.to_float(self.shape())
        scale = self._bkd.to_float(self.scale())
        return f"GammaMarginal(shape={shape}, scale={scale})"
