"""
Tests for GammaMarginal distribution.
"""

import math
from typing import Callable

import pytest
from scipy import stats

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.jacobian import (
    FunctionWithJacobianFromCallable,
)
from pyapprox.probability.univariate import GammaMarginal
from pyapprox.probability.univariate._incomplete_gamma import (
    inverse_regularized_lower_gamma,
    iterations_for_max_shape,
    regularized_lower_gamma,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.gamma_cdf_reference import GAMMA_CDF_REFERENCE
from tests._helpers.gamma_quantile_reference import GAMMA_QUANTILE_REFERENCE


class TestGammaMarginal:
    """Tests for GammaMarginal."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd) -> None:
        self._bkd = bkd
        self._shape = 2.0
        self._scale = 1.5
        self._dist = GammaMarginal(self._shape, self._scale, self._bkd)
        self._scipy_dist = stats.gamma(self._shape, scale=self._scale)

    def test_nvars(self) -> None:
        """Test nvars returns 1."""
        assert self._dist.nvars() == 1

    def test_shape_parameters(self) -> None:
        """Test shape, scale and rate accessors return (1,) arrays."""
        assert self._dist.shape().shape == (1,)
        assert self._dist.scale().shape == (1,)
        assert self._dist.rate().shape == (1,)
        self._bkd.assert_allclose(
            self._dist.shape(), self._bkd.asarray([self._shape]), rtol=1e-12
        )
        self._bkd.assert_allclose(
            self._dist.scale(), self._bkd.asarray([self._scale]), rtol=1e-12
        )
        self._bkd.assert_allclose(
            self._dist.rate(), self._bkd.asarray([1.0 / self._scale]), rtol=1e-12
        )

    def test_pdf_matches_scipy(self) -> None:
        """Test PDF matches scipy."""
        samples = self._bkd.asarray([[0.5, 1.0, 2.0, 3.0]])
        pdf_vals = self._dist(samples)
        expected = self._bkd.asarray([self._scipy_dist.pdf([0.5, 1.0, 2.0, 3.0])])
        assert self._bkd.allclose(pdf_vals, expected, rtol=1e-10)

    def test_logpdf_matches_scipy(self) -> None:
        """Test logpdf matches scipy."""
        samples = self._bkd.asarray([[0.5, 1.0, 2.0, 3.0]])
        logpdf_vals = self._dist.logpdf(samples)
        expected = self._bkd.asarray([self._scipy_dist.logpdf([0.5, 1.0, 2.0, 3.0])])
        assert self._bkd.allclose(logpdf_vals, expected, rtol=1e-10)

    def test_cdf_matches_scipy(self) -> None:
        """Test CDF matches scipy."""
        samples = self._bkd.asarray([[0.5, 1.0, 2.0, 3.0]])
        cdf_vals = self._dist.cdf(samples)
        expected = self._bkd.asarray([self._scipy_dist.cdf([0.5, 1.0, 2.0, 3.0])])
        assert self._bkd.allclose(cdf_vals, expected, rtol=1e-10)

    def test_invcdf_matches_scipy(self) -> None:
        """Test invcdf matches scipy ppf."""
        probs = self._bkd.asarray([[0.1, 0.5, 0.9]])
        invcdf_vals = self._dist.invcdf(probs)
        expected = self._bkd.asarray([self._scipy_dist.ppf([0.1, 0.5, 0.9])])
        assert self._bkd.allclose(invcdf_vals, expected, rtol=1e-10)

    def test_cdf_invcdf_inverse(self) -> None:
        """Test cdf(invcdf(p)) = p."""
        probs = self._bkd.asarray([[0.1, 0.5, 0.9]])
        recovered = self._dist.cdf(self._dist.invcdf(probs))
        assert self._bkd.allclose(recovered, probs, rtol=1e-6)

    def test_invcdf_cdf_inverse(self) -> None:
        """Test invcdf(cdf(x)) = x."""
        samples = self._bkd.asarray([[0.5, 1.0, 2.0]])
        recovered = self._dist.invcdf(self._dist.cdf(samples))
        assert self._bkd.allclose(recovered, samples, rtol=1e-6)

    def test_rvs_shape(self) -> None:
        """Test rvs returns correct shape."""
        samples = self._dist.rvs(100)
        assert samples.shape == (1, 100)

    def test_rvs_positive(self) -> None:
        """Test rvs produces positive samples."""
        samples = self._dist.rvs(1000)
        samples_flat = self._bkd.flatten(samples)
        assert self._bkd.to_bool(self._bkd.all(samples_flat >= 0.0))

    def test_logpdf_exp_equals_pdf(self) -> None:
        """Test exp(logpdf) = pdf."""
        samples = self._bkd.asarray([[0.5, 1.0, 2.0]])
        pdf_vals = self._dist(samples)
        logpdf_vals = self._dist.logpdf(samples)
        assert self._bkd.allclose(self._bkd.exp(logpdf_vals), pdf_vals, rtol=1e-10)

    def test_mean_variance(self) -> None:
        """Test mean and variance match scipy."""
        assert self._bkd.allclose(
            self._bkd.asarray([self._dist.mean_value()]),
            self._bkd.asarray([self._scipy_dist.mean()]),
            atol=1e-10,
        )
        assert self._bkd.allclose(
            self._bkd.asarray([self._dist.variance()]),
            self._bkd.asarray([self._scipy_dist.var()]),
            atol=1e-10,
        )
        assert self._bkd.allclose(
            self._bkd.asarray([self._dist.std()]),
            self._bkd.asarray([self._scipy_dist.std()]),
            atol=1e-10,
        )

    def test_is_bounded(self) -> None:
        """Test Gamma is not bounded (unbounded on right)."""
        assert not self._dist.is_bounded()

    def test_bounds(self) -> None:
        """Test bounds are [0, inf]."""
        lower, upper = self._dist.bounds()
        assert self._bkd.allclose(
            self._bkd.asarray([lower]),
            self._bkd.asarray([0.0]),
            atol=1e-10,
        )
        assert upper == float("inf")

    def test_interval(self) -> None:
        """Test interval contains correct probability."""
        alpha = 0.95
        interval = self._dist.interval(alpha)
        # interval returns shape (1, 2) with [lower, upper] bounds
        assert interval.shape == (1, 2)
        lower, upper = float(interval[0, 0]), float(interval[0, 1])
        assert lower > 0.0
        assert lower < upper
        # Check probability content
        prob = self._scipy_dist.cdf(upper) - self._scipy_dist.cdf(lower)
        assert self._bkd.allclose(
            self._bkd.asarray([prob]),
            self._bkd.asarray([alpha]),
            atol=1e-6,
        )

    def test_invcdf_jacobian(self) -> None:
        """Test invcdf Jacobian = 1/pdf at quantile."""
        probs = self._bkd.asarray([[0.25, 0.5, 0.75]])
        jacobian = self._dist.invcdf_jacobian(probs)
        quantiles = self._dist.invcdf(probs)
        pdf_at_quantiles = self._dist(quantiles)
        assert self._bkd.allclose(jacobian, 1.0 / pdf_at_quantiles, rtol=1e-6)

    def test_logpdf_jacobian_derivative_checker(self) -> None:
        """Test logpdf Jacobian using DerivativeChecker."""

        def fun(sample):
            # sample is (1, 1), logpdf returns (1, 1)
            logpdf = self._dist.logpdf(sample)
            return logpdf.T  # Return (nsamples, nqoi) = (1, 1)

        def jacobian(sample):
            # sample is (1, 1), logpdf_jacobian returns (1, 1)
            return self._dist.logpdf_jacobian(sample)

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1,
            nvars=1,
            fun=fun,
            jacobian=jacobian,
            bkd=self._bkd,
        )

        checker = DerivativeChecker(function_obj)
        # Use a sample away from 0 to avoid numerical issues
        sample = self._bkd.asarray([[1.5]])
        fd_eps = self._bkd.asarray([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
        errors = checker.check_derivatives(sample, fd_eps=fd_eps)
        assert float(checker.error_ratio(errors[0])) <= 1e-5

    def test_equality(self) -> None:
        """Test equality comparison."""
        dist2 = GammaMarginal(self._shape, self._scale, self._bkd)
        dist3 = GammaMarginal(1.0, 1.0, self._bkd)
        assert self._dist == dist2
        assert self._dist != dist3

    def test_invalid_parameters_raise(self) -> None:
        """Test invalid parameters raise ValueError."""
        with pytest.raises(ValueError):
            GammaMarginal(0.0, 1.0, self._bkd)  # shape <= 0
        with pytest.raises(ValueError):
            GammaMarginal(-1.0, 1.0, self._bkd)  # shape < 0
        with pytest.raises(ValueError):
            GammaMarginal(1.0, 0.0, self._bkd)  # scale <= 0
        with pytest.raises(ValueError):
            GammaMarginal(1.0, -1.0, self._bkd)  # scale < 0

    def test_repr(self) -> None:
        """Test string representation."""
        repr_str = repr(self._dist)
        assert "GammaMarginal" in repr_str
        assert str(self._shape) in repr_str
        assert str(self._scale) in repr_str

    def test_exponential_distribution(self) -> None:
        """Test special case: shape=1 gives exponential distribution."""
        exp_dist = GammaMarginal(shape=1.0, scale=2.0, bkd=self._bkd)
        scipy_exp = stats.expon(scale=2.0)

        samples = self._bkd.asarray([[0.5, 1.0, 2.0]])
        pdf_vals = exp_dist(samples)
        expected = self._bkd.asarray([scipy_exp.pdf([0.5, 1.0, 2.0])])
        assert self._bkd.allclose(pdf_vals, expected, rtol=1e-10)

    def test_ppf_alias(self) -> None:
        """Test ppf is alias for invcdf."""
        probs = self._bkd.asarray([[0.25, 0.5, 0.75]])
        assert self._bkd.allclose(
            self._dist.ppf(probs), self._dist.invcdf(probs), rtol=1e-10
        )


def _grad_of_sum(
    bkd: AutodiffBackend[Array], fun: Callable[[Array], Array], samples: Array
) -> Array:
    """Autodiff gradient of ``sum(fun(samples))`` for ``samples`` of shape
    ``(1, nsamples)``, shaped like ``samples``."""
    nsamples = samples.shape[1]

    def total(flat: Array) -> Array:
        return bkd.reshape(bkd.sum(fun(bkd.reshape(flat, (1, nsamples)))), (1,))

    return bkd.reshape(bkd.jacobian(total, bkd.flatten(samples)), (1, nsamples))


class TestGammaMarginalAutograd:
    """Autodiff derivatives of GammaMarginal w.r.t. its argument."""

    SHAPE = 2.0
    SCALE = 1.5

    def test_logpdf_gradient_wrt_samples(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d/dx log f(x) = (k-1)/x - rate."""
        bkd = autodiff_bkd
        dist = GammaMarginal(self.SHAPE, self.SCALE, bkd)
        samples = bkd.asarray([[0.5, 1.0, 2.0]])
        rate = 1.0 / self.SCALE
        expected = (self.SHAPE - 1.0) / samples - rate
        bkd.assert_allclose(
            _grad_of_sum(bkd, dist.logpdf, samples), expected, rtol=1e-6
        )

    def test_pdf_gradient_wrt_samples(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d/dx pdf = pdf * d/dx log(pdf)."""
        bkd = autodiff_bkd
        dist = GammaMarginal(self.SHAPE, self.SCALE, bkd)
        samples = bkd.asarray([[0.5, 1.0, 2.0]])
        rate = 1.0 / self.SCALE
        expected = dist(samples) * ((self.SHAPE - 1.0) / samples - rate)
        bkd.assert_allclose(_grad_of_sum(bkd, dist, samples), expected, rtol=1e-6)

    def test_parameter_accessors_keep_the_graph(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """shape(), scale() and rate() differentiate in the log
        hyperparameters (log k, log s): the Jacobian of (k, s, 1/s) is
        [[k, 0], [0, s], [0, -1/s]]."""
        bkd = autodiff_bkd
        dist = GammaMarginal(self.SHAPE, self.SCALE, bkd)

        def parameters(params: Array) -> Array:
            dist.hyp_list().set_active_values(params)
            return bkd.concatenate([dist.shape(), dist.scale(), dist.rate()])

        params = dist.hyp_list().get_active_values()
        jacobian = bkd.jacobian(parameters, params)
        dist.hyp_list().set_active_values(params)
        expected = bkd.asarray(
            [[self.SHAPE, 0.0], [0.0, self.SCALE], [0.0, -1.0 / self.SCALE]]
        )
        bkd.assert_allclose(jacobian, expected, rtol=1e-12)


def _reference_columns(bkd: Backend[Array]) -> tuple[Array, ...]:
    """The mpmath table as backend columns: shape, x, P, dP/dk, d2P/dk2."""
    return tuple(bkd.asarray(list(column)) for column in zip(*GAMMA_CDF_REFERENCE))


class TestGammaCDF:
    """The CDF, the regularized incomplete gamma function P(k, x), against
    mpmath (60 digits) on shapes 0.05 to 100 and x from 1e-3 to 3k,
    including x = k, the slowest point, and k < 1, where the quadrature
    this replaced was off by up to 0.24 in P and 1.3 in dP/dk (0.65 at
    k = 0.3, x = 1, a row of the table)."""

    NITERATIONS = iterations_for_max_shape(100.0)

    def test_values_match_mpmath(self, bkd: Backend[Array]) -> None:
        """P to 1e-12 relative to P itself (P near 1 cannot carry its
        complement Q better than eps/Q, so relative to P is the check)."""
        shape, x, value, _, _ = _reference_columns(bkd)
        bkd.assert_allclose(
            regularized_lower_gamma(shape, x, bkd, self.NITERATIONS),
            value,
            rtol=1e-12,
            atol=0.0,
        )

    def test_shape_derivative_matches_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """dP/dk by autodiff to 1e-11 relative."""
        bkd = autodiff_bkd
        shape, x, _, first, _ = _reference_columns(bkd)

        def cdf(k: Array) -> Array:
            return regularized_lower_gamma(k, x, bkd, self.NITERATIONS)

        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(cdf, shape)), first, rtol=1e-11, atol=0.0
        )

    def test_second_shape_derivative_matches_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d2P/dk2 by autodiff to 1e-8 of |dP/dk|. torch's trigamma, which
        the second derivative of lgamma uses, is accurate to about 5e-10
        relative; d2P/dk2 also passes near zero where x ~ k, so the error
        is scaled by the first derivative."""
        bkd = autodiff_bkd
        shape, x, _, first, second = _reference_columns(bkd)

        def total(k: Array) -> Array:
            # Each P depends on its own shape only, so the Hessian of the
            # sum is diagonal and its product with ones is d2P/dk2.
            return bkd.sum(regularized_lower_gamma(k, x, bkd, self.NITERATIONS))

        computed = bkd.hvp(total, shape, bkd.ones_like(shape))
        scaled_error = bkd.abs(computed - second) / bkd.abs(first)
        bkd.assert_allclose(scaled_error, bkd.zeros_like(scaled_error), atol=1e-8)

    def test_sample_derivative_is_pdf(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d cdf / dx is the pdf, to 1e-12, for shapes below, at and above
        one, on both methods' sides of x = k + 1."""
        bkd = autodiff_bkd
        for shape, scale in ((0.3, 1.5), (1.0, 2.0), (2.0, 1.5), (50.0, 0.5)):
            dist = GammaMarginal(shape, scale, bkd)
            samples = bkd.asarray([[0.01, 0.5, 2.0, 5.0, 30.0]]) * scale
            bkd.assert_allclose(
                _grad_of_sum(bkd, dist.cdf, samples), dist.pdf(samples), rtol=1e-12
            )

    def test_parameter_derivatives_through_the_marginal(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """The marginal's hyperparameters are log(shape) and log(scale), so
        d cdf / d log(shape) = k dP/dk and d cdf / d log(scale) = -x pdf(x),
        here at scale 1, where the first comes from the mpmath table."""
        bkd = autodiff_bkd
        rows = [row for row in GAMMA_CDF_REFERENCE if row[0] in (0.3, 8.0)]
        for shape, x, _, first, _ in rows:
            dist = GammaMarginal(shape, 1.0, bkd)
            sample = bkd.asarray([[x]])

            def cdf(params: Array) -> Array:
                dist.hyp_list().set_active_values(params)
                return bkd.flatten(dist.cdf(sample))

            params = dist.hyp_list().get_active_values()
            jacobian = bkd.jacobian(cdf, params)
            dist.hyp_list().set_active_values(params)
            expected = bkd.asarray(
                [[shape * first, -x * bkd.to_float(dist.pdf(sample)[0, 0])]]
            )
            bkd.assert_allclose(jacobian, expected, rtol=1e-11)

    def test_gradients_finite_at_switch_points(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """No NaN or inf in the gradient where the method switches
        (x = k + 1), at x = k, and at the support end x = 0, where the
        CDF is 0 and its unused branches are evaluated at safe points."""
        bkd = autodiff_bkd
        shape = 2.0
        samples = bkd.asarray([[0.0, shape, shape + 1.0 - 1e-12, shape + 1.0, 3.5]])
        for k in (0.3, shape, 30.0):
            dist = GammaMarginal(k, 1.0, bkd)
            in_x = _grad_of_sum(bkd, dist.cdf, samples)

            def total(params: Array, dist: GammaMarginal[Array] = dist) -> Array:
                dist.hyp_list().set_active_values(params)
                return bkd.reshape(bkd.sum(dist.cdf(samples)), (1,))

            params = dist.hyp_list().get_active_values()
            in_params = bkd.jacobian(total, params)
            dist.hyp_list().set_active_values(params)
            assert bkd.to_bool(bkd.all(bkd.isfinite(in_x)))
            assert bkd.to_bool(bkd.all(bkd.isfinite(in_params)))

    def test_sample_derivative_at_tiny_samples(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d cdf / dx is the pdf at x = 1e-20 and 1e-100 for shapes below
        10, where x / 10 - 1 rounds to -1 on the large-shape branch the
        element does not use (its log1p(-1) once sent NaN into the
        gradient). P itself stays above underflow (5e-201 at shape 2)."""
        bkd = autodiff_bkd
        samples = bkd.asarray([[1e-20, 1e-100]])
        for shape in (0.5, 2.0):
            dist = GammaMarginal(shape, 1.0, bkd)
            bkd.assert_allclose(
                _grad_of_sum(bkd, dist.cdf, samples), dist.pdf(samples), rtol=1e-12
            )

    def test_max_shape(self, bkd: Backend[Array]) -> None:
        """A shape above max_shape raises; raising max_shape admits it and
        keeps the CDF exact there (k = 1000 at x = k, the slowest point,
        and x = 1.1 k), against SciPy, accurate to rounding where P is
        not small."""
        with pytest.raises(ValueError, match="max_shape"):
            GammaMarginal(150.0, 1.0, bkd)
        dist = GammaMarginal(1000.0, 1.0, bkd, max_shape=1000.0)
        x = [1000.0, 1100.0]
        bkd.assert_allclose(
            dist.cdf(bkd.asarray([x])),
            bkd.asarray([stats.gamma(1000.0).cdf(x)]),
            rtol=1e-12,
        )

    def test_iterations_for_max_shape(self) -> None:
        """148 at the default 100, 365 at 1000; positive only."""
        assert iterations_for_max_shape(100.0) == 148
        assert iterations_for_max_shape(1000.0) == math.ceil(10 * math.sqrt(1000)) + 48
        with pytest.raises(ValueError):
            iterations_for_max_shape(0.0)


def _quantile_columns(bkd: Backend[Array]) -> tuple[Array, ...]:
    """The mpmath quantile table as backend columns: k, p, x, dx/dp,
    dx/dk, d2x/dk2."""
    return tuple(bkd.asarray(list(column)) for column in zip(*GAMMA_QUANTILE_REFERENCE))


class TestGammaQuantile:
    """The quantile, SciPy's value moved by one Halley step on the backend
    CDF, against mpmath (150 digits) for shapes 0.05 to 1000 and p from
    1e-12 to 1 - 1e-12. The quantile it replaced cut the torch graph
    (requires_grad=False) and took its upper tail from P, which rounds
    to 1 there."""

    NITERATIONS = iterations_for_max_shape(1000.0)

    def _quantile(self, shape: Array, probs: Array, bkd: Backend[Array]) -> Array:
        return inverse_regularized_lower_gamma(shape, probs, bkd, self.NITERATIONS)

    def test_values_match_mpmath(self, bkd: Backend[Array]) -> None:
        shape, probs, x, _, _, _ = _quantile_columns(bkd)
        bkd.assert_allclose(self._quantile(shape, probs, bkd), x, rtol=1e-13)

    def test_ends(self, autodiff_bkd: AutodiffBackend[Array]) -> None:
        """p = 0 and 1 give 0 and inf, with finite (zero) derivatives."""
        bkd = autodiff_bkd
        shape = bkd.asarray([0.3, 0.3, 4.0, 4.0])
        probs = bkd.asarray([0.0, 1.0, 0.0, 1.0])
        bkd.assert_allclose(
            self._quantile(shape, probs, bkd),
            bkd.asarray([0.0, math.inf, 0.0, math.inf]),
        )

        def finite_part(k: Array) -> Array:
            values = self._quantile(k, probs, bkd)
            return bkd.where(bkd.isinf(values), 0.0, values)

        bkd.assert_allclose(bkd.jacobian(finite_part, shape), bkd.zeros((4, 4)))

    def test_probability_derivative_is_inverse_density(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd
        shape, probs, _, in_p, _, _ = _quantile_columns(bkd)

        def quantile(p: Array) -> Array:
            return self._quantile(shape, p, bkd)

        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(quantile, probs)), in_p, rtol=1e-12, atol=0.0
        )

    def test_shape_derivative_matches_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """dx/dk = -P_k / f, the implicit-function derivative."""
        bkd = autodiff_bkd
        shape, probs, _, _, in_k, _ = _quantile_columns(bkd)

        def quantile(k: Array) -> Array:
            return self._quantile(k, probs, bkd)

        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(quantile, shape)), in_k, rtol=1e-11, atol=0.0
        )

    def test_second_shape_derivative_matches_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d2x/dk2 to 1e-8 of |dx/dk| (torch's trigamma, as for the CDF).
        A Newton step in place of the Halley step loses the term
        -f_x P_k^2 / f^3 and fails this."""
        bkd = autodiff_bkd
        shape, probs, _, _, first, second = _quantile_columns(bkd)

        def total(k: Array) -> Array:
            # Each quantile depends on its own shape: the Hessian is diagonal.
            return bkd.sum(self._quantile(k, probs, bkd))

        computed = bkd.hvp(total, shape, bkd.ones_like(shape))
        scaled_error = bkd.abs(computed - second) / bkd.abs(first)
        bkd.assert_allclose(scaled_error, bkd.zeros_like(scaled_error), atol=1e-8)

    def test_reparameterized_loss_through_the_marginal(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """A VI-style loss L = sum_i invcdf(p_i) in the hyperparameters
        (log k, log s), at scale 1: dL/dlog k = k sum x', dL/dlog s =
        sum x, and the Hessian's first column is
        (k^2 sum x'' + k sum x', k sum x'), from the mpmath table."""
        bkd = autodiff_bkd
        for shape in (0.3, 8.0):
            rows = [row for row in GAMMA_QUANTILE_REFERENCE if row[0] == shape]
            dist = GammaMarginal(shape, 1.0, bkd)
            probs = bkd.asarray([[row[1] for row in rows]])
            values = sum(row[2] for row in rows)
            first = sum(row[4] for row in rows)
            second = sum(row[5] for row in rows)

            def loss(params: Array, dist: GammaMarginal[Array] = dist) -> Array:
                dist.hyp_list().set_active_values(params)
                return bkd.sum(dist.invcdf(probs))

            def loss_1d(params: Array, dist: GammaMarginal[Array] = dist) -> Array:
                return bkd.reshape(loss(params, dist), (1,))

            params = dist.hyp_list().get_active_values()
            gradient = bkd.jacobian(loss_1d, params)
            column = bkd.hvp(loss, params, bkd.asarray([1.0, 0.0]))
            dist.hyp_list().set_active_values(params)
            bkd.assert_allclose(
                gradient, bkd.asarray([[shape * first, values]]), rtol=1e-11
            )
            bkd.assert_allclose(
                column,
                bkd.asarray([shape**2 * second + shape * first, shape * first]),
                rtol=1e-8,
            )

    def test_scale_and_changed_parameters(self, bkd: Backend[Array]) -> None:
        """invcdf is scale times the unit-rate quantile, and follows a
        change of the hyperparameters after construction."""
        rows = [row for row in GAMMA_QUANTILE_REFERENCE if row[0] in (2.0, 20.0)]
        dist = GammaMarginal(2.0, 1.0, bkd)
        for shape, prob, x, _, _, _ in rows:
            dist.hyp_list().set_values(bkd.log(bkd.asarray([shape, 2.5])))
            bkd.assert_allclose(
                dist.invcdf(bkd.asarray([[prob]])),
                bkd.asarray([[2.5 * x]]),
                rtol=1e-13,
            )
