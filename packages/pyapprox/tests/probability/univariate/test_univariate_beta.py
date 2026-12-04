"""
Tests for BetaMarginal distribution.
"""

from typing import Callable

import numpy as np
import pytest
from scipy import stats

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.jacobian import (
    FunctionWithJacobianFromCallable,
)
from pyapprox.probability.univariate import BetaMarginal
from pyapprox.probability.univariate._incomplete_beta import (
    inverse_regularized_incomplete_beta,
    iterations_for_max_shape,
    regularized_incomplete_beta,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.numpy import NumpyBkd
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.beta_cdf_reference import BETA_CDF_REFERENCE
from tests._helpers.beta_quantile_reference import BETA_QUANTILE_REFERENCE

# Test configurations: (name, alpha, beta, lb, ub)
BETA_CONFIGS = [
    ("canonical_2_5", 2.0, 5.0, 0.0, 1.0),
    ("canonical_5_2", 5.0, 2.0, 0.0, 1.0),
    ("symmetric_3_3", 3.0, 3.0, 0.0, 1.0),
    ("scaled_2_5_02", 2.0, 5.0, 0.0, 2.0),
    ("scaled_5_2_25", 5.0, 2.0, 2.0, 5.0),
    ("negative_3_3", 3.0, 3.0, -1.0, 3.0),
    ("wide_2_2", 2.0, 2.0, -10.0, 10.0),
]

# TODO: Fix typing issues
# TODO: Remove redundancies in TestBetaMarginal and TestBetaMarginalParametrized
# TODO: Is TestBetaMarginalBoundsValidation needed


class TestBetaMarginal:
    """Tests for BetaMarginal."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd) -> None:
        self._bkd = bkd
        self._alpha = 2.0
        self._beta = 5.0
        self._dist = BetaMarginal(self._alpha, self._beta, self._bkd)
        self._scipy_dist = stats.beta(self._alpha, self._beta)

    def test_nvars(self) -> None:
        """Test nvars returns 1."""
        assert self._dist.nvars() == 1

    def test_shape_parameters(self) -> None:
        """Test shape parameter accessors return (1,) arrays."""
        assert self._dist.alpha().shape == (1,)
        assert self._dist.beta().shape == (1,)
        self._bkd.assert_allclose(
            self._dist.alpha(), self._bkd.asarray([self._alpha]), rtol=1e-12
        )
        self._bkd.assert_allclose(
            self._dist.beta(), self._bkd.asarray([self._beta]), rtol=1e-12
        )

    def test_pdf_matches_scipy(self) -> None:
        """Test PDF matches scipy."""
        samples = self._bkd.asarray([[0.1, 0.3, 0.5, 0.7]])
        pdf_vals = self._dist(samples)
        expected = self._bkd.asarray([self._scipy_dist.pdf([0.1, 0.3, 0.5, 0.7])])
        assert self._bkd.allclose(pdf_vals, expected, rtol=1e-10)

    def test_logpdf_matches_scipy(self) -> None:
        """Test logpdf matches scipy."""
        samples = self._bkd.asarray([[0.1, 0.3, 0.5, 0.7]])
        logpdf_vals = self._dist.logpdf(samples)
        expected = self._bkd.asarray([self._scipy_dist.logpdf([0.1, 0.3, 0.5, 0.7])])
        assert self._bkd.allclose(logpdf_vals, expected, rtol=1e-10)

    def test_cdf_matches_scipy(self) -> None:
        """Test CDF matches scipy."""
        samples = self._bkd.asarray([[0.1, 0.3, 0.5, 0.7]])
        cdf_vals = self._dist.cdf(samples)
        expected = self._bkd.asarray([self._scipy_dist.cdf([0.1, 0.3, 0.5, 0.7])])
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
        samples = self._bkd.asarray([[0.2, 0.4, 0.6]])
        recovered = self._dist.invcdf(self._dist.cdf(samples))
        assert self._bkd.allclose(recovered, samples, rtol=1e-6)

    def test_rvs_shape(self) -> None:
        """Test rvs returns correct shape."""
        samples = self._dist.rvs(100)
        assert samples.shape == (1, 100)

    def test_rvs_in_bounds(self) -> None:
        """Test rvs produces samples in [0, 1]."""
        samples = self._dist.rvs(1000)
        samples_flat = self._bkd.flatten(samples)
        assert self._bkd.to_bool(self._bkd.all(samples_flat >= 0.0))
        assert self._bkd.to_bool(self._bkd.all(samples_flat <= 1.0))

    def test_logpdf_exp_equals_pdf(self) -> None:
        """Test exp(logpdf) = pdf."""
        samples = self._bkd.asarray([[0.2, 0.4, 0.6]])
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
        """Test Beta is bounded."""
        assert self._dist.is_bounded()

    def test_bounds(self) -> None:
        """Test bounds are [0, 1]."""
        lower, upper = self._dist.bounds()
        assert self._bkd.allclose(
            self._bkd.asarray([lower]),
            self._bkd.asarray([0.0]),
            atol=1e-10,
        )
        assert self._bkd.allclose(
            self._bkd.asarray([upper]),
            self._bkd.asarray([1.0]),
            atol=1e-10,
        )

    def test_interval(self) -> None:
        """Test interval contains correct probability."""
        alpha = 0.95
        interval = self._dist.interval(alpha)
        # interval returns shape (1, 2) with [lower, upper] bounds
        assert interval.shape == (1, 2)
        lower, upper = float(interval[0, 0]), float(interval[0, 1])
        assert lower < 0.5
        assert upper > 0.5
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
        sample = self._bkd.asarray([[0.3]])
        # Use smaller fd_eps to stay within [0, 1] bounds
        fd_eps = self._bkd.asarray([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
        errors = checker.check_derivatives(sample, fd_eps=fd_eps)
        assert float(checker.error_ratio(errors[0])) <= 1e-6

    def test_equality(self) -> None:
        """Test equality comparison."""
        dist2 = BetaMarginal(self._alpha, self._beta, self._bkd)
        dist3 = BetaMarginal(1.0, 1.0, self._bkd)
        assert self._dist == dist2
        assert self._dist != dist3

    def test_invalid_parameters_raise(self) -> None:
        """Test invalid parameters raise ValueError."""
        with pytest.raises(ValueError):
            BetaMarginal(0.0, 1.0, self._bkd)
        with pytest.raises(ValueError):
            BetaMarginal(1.0, -1.0, self._bkd)


class TestBetaMarginalParametrized:
    """Parametrized tests for BetaMarginal with various shapes and bounds."""

    def _create_dist(self, bkd, alpha: float, beta: float, lb: float, ub: float):
        """Create BetaMarginal and scipy reference distribution."""
        scale = ub - lb
        dist = BetaMarginal(alpha, beta, bkd, lb=lb, ub=ub)
        scipy_dist = stats.beta(alpha, beta, loc=lb, scale=scale)
        return dist, scipy_dist

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_bounds_accessors(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test bounds accessor methods for various configurations."""
        dist, _ = self._create_dist(bkd, alpha, beta, lb, ub)
        bkd.assert_allclose(bkd.asarray([dist.lower()]), bkd.asarray([lb]), atol=1e-10)
        bkd.assert_allclose(bkd.asarray([dist.upper()]), bkd.asarray([ub]), atol=1e-10)
        lower, upper = dist.bounds()
        bkd.assert_allclose(
            bkd.asarray([lower, upper]), bkd.asarray([lb, ub]), atol=1e-10
        )

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_pdf_matches_scipy(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test PDF matches scipy for various configurations."""
        dist, scipy_dist = self._create_dist(bkd, alpha, beta, lb, ub)
        # Generate sample points within [lb, ub]
        scale = ub - lb
        test_points = [
            lb + 0.1 * scale,
            lb + 0.3 * scale,
            lb + 0.5 * scale,
            lb + 0.7 * scale,
            lb + 0.9 * scale,
        ]
        samples = bkd.asarray([test_points])
        pdf_vals = dist(samples)
        expected = bkd.asarray([scipy_dist.pdf(test_points)])
        bkd.assert_allclose(pdf_vals, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_logpdf_matches_scipy(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test logpdf matches scipy for various configurations."""
        dist, scipy_dist = self._create_dist(bkd, alpha, beta, lb, ub)
        scale = ub - lb
        test_points = [
            lb + 0.1 * scale,
            lb + 0.3 * scale,
            lb + 0.5 * scale,
            lb + 0.7 * scale,
            lb + 0.9 * scale,
        ]
        samples = bkd.asarray([test_points])
        logpdf_vals = dist.logpdf(samples)
        expected = bkd.asarray([scipy_dist.logpdf(test_points)])
        bkd.assert_allclose(logpdf_vals, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_cdf_matches_scipy(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test CDF matches scipy for various configurations."""
        dist, scipy_dist = self._create_dist(bkd, alpha, beta, lb, ub)
        scale = ub - lb
        test_points = [
            lb + 0.1 * scale,
            lb + 0.3 * scale,
            lb + 0.5 * scale,
            lb + 0.7 * scale,
            lb + 0.9 * scale,
        ]
        samples = bkd.asarray([test_points])
        cdf_vals = dist.cdf(samples)
        expected = bkd.asarray([scipy_dist.cdf(test_points)])
        bkd.assert_allclose(cdf_vals, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_invcdf_matches_scipy(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test invcdf matches scipy ppf for various configurations."""
        dist, scipy_dist = self._create_dist(bkd, alpha, beta, lb, ub)
        probs = bkd.asarray([[0.1, 0.5, 0.9]])
        invcdf_vals = dist.invcdf(probs)
        expected = bkd.asarray([scipy_dist.ppf([0.1, 0.5, 0.9])])
        # Use atol for values near zero (e.g., symmetric distributions)
        bkd.assert_allclose(invcdf_vals, expected, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_cdf_invcdf_inverse(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test cdf(invcdf(p)) = p for various configurations."""
        dist, _ = self._create_dist(bkd, alpha, beta, lb, ub)
        probs = bkd.asarray([[0.1, 0.5, 0.9]])
        recovered = dist.cdf(dist.invcdf(probs))
        bkd.assert_allclose(recovered, probs, rtol=1e-6)

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_mean_value_matches_scipy(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test mean_value matches scipy for various configurations."""
        dist, scipy_dist = self._create_dist(bkd, alpha, beta, lb, ub)
        bkd.assert_allclose(
            bkd.asarray([dist.mean_value()]),
            bkd.asarray([scipy_dist.mean()]),
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_variance_matches_scipy(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test variance matches scipy for various configurations."""
        dist, scipy_dist = self._create_dist(bkd, alpha, beta, lb, ub)
        bkd.assert_allclose(
            bkd.asarray([dist.variance()]),
            bkd.asarray([scipy_dist.var()]),
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_rvs_in_bounds(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test rvs produces samples in [lb, ub]."""
        np.random.seed(42)
        dist, _ = self._create_dist(bkd, alpha, beta, lb, ub)
        samples = dist.rvs(1000)
        samples_flat = bkd.flatten(samples)
        assert bkd.to_bool(bkd.all(samples_flat >= lb))
        assert bkd.to_bool(bkd.all(samples_flat <= ub))

    @pytest.mark.parametrize(
        "name,alpha,beta,lb,ub",
        BETA_CONFIGS,
    )
    def test_logpdf_jacobian(
        self, bkd, name: str, alpha: float, beta: float, lb: float, ub: float
    ) -> None:
        """Test logpdf Jacobian using DerivativeChecker."""
        dist, _ = self._create_dist(bkd, alpha, beta, lb, ub)

        def fun(sample):
            return dist.logpdf(sample).T

        def jacobian(sample):
            return dist.logpdf_jacobian(sample)

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1, nvars=1, fun=fun, jacobian=jacobian, bkd=bkd
        )

        checker = DerivativeChecker(function_obj)
        # Sample in the middle of the domain
        scale = ub - lb
        # Sample at 50% of domain to stay away from boundaries
        sample = bkd.asarray([[lb + 0.5 * scale]])
        # Scale fd_eps relative to the domain size for wide bounds
        base_eps = bkd.asarray([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
        fd_eps = base_eps * max(1.0, scale / 10.0)
        errors = checker.check_derivatives(sample, fd_eps=fd_eps)
        assert float(checker.error_ratio(errors[0])) <= 1e-5


class TestBetaMarginalBoundsValidation:
    """Tests for bounds validation in BetaMarginal."""

    def test_invalid_bounds_lb_equals_ub(self) -> None:
        """Test that lb == ub raises ValueError."""
        bkd = NumpyBkd()
        with pytest.raises(ValueError):
            BetaMarginal(2.0, 5.0, bkd, lb=1.0, ub=1.0)

    def test_invalid_bounds_lb_greater_ub(self) -> None:
        """Test that lb > ub raises ValueError."""
        bkd = NumpyBkd()
        with pytest.raises(ValueError):
            BetaMarginal(2.0, 5.0, bkd, lb=2.0, ub=1.0)

    def test_equality_includes_bounds(self) -> None:
        """Test that equality comparison includes bounds."""
        bkd = NumpyBkd()
        dist1 = BetaMarginal(2.0, 5.0, bkd, lb=0.0, ub=2.0)
        dist2 = BetaMarginal(2.0, 5.0, bkd, lb=0.0, ub=2.0)
        dist3 = BetaMarginal(2.0, 5.0, bkd, lb=0.0, ub=1.0)
        assert dist1 == dist2
        assert dist1 != dist3


def _reference_columns(bkd: Backend[Array]) -> tuple[Array, ...]:
    """The mpmath table as backend columns: a, b, x, I, dI/da, dI/db,
    d2I/da2."""
    return tuple(bkd.asarray(list(column)) for column in zip(*BETA_CDF_REFERENCE))


def _grad_of_sum(
    bkd: AutodiffBackend[Array], fun: Callable[[Array], Array], samples: Array
) -> Array:
    """Autodiff gradient of ``sum(fun(samples))`` for ``samples`` of shape
    ``(1, nsamples)``, shaped like ``samples``."""
    nsamples = samples.shape[1]

    def total(flat: Array) -> Array:
        return bkd.reshape(bkd.sum(fun(bkd.reshape(flat, (1, nsamples)))), (1,))

    return bkd.reshape(bkd.jacobian(total, bkd.flatten(samples)), (1, nsamples))


class TestBetaCDF:
    """The CDF, the regularized incomplete beta function I_x(a, b),
    against mpmath (150 digits) on shapes 0.2 to 1000 with x from 1e-3 to
    0.999, at the switch point of the continued fraction and two standard
    deviations either side of the mean. The quadrature this replaced was
    off by up to 1.8e-2 for shapes below 1 (Beta(0.4, 0.6))."""

    NITERATIONS = iterations_for_max_shape(1000.0)

    def test_values_match_mpmath(self, bkd: Backend[Array]) -> None:
        """I to 1e-12 relative to I."""
        a, b, x, value, _, _, _ = _reference_columns(bkd)
        bkd.assert_allclose(
            regularized_incomplete_beta(a, b, x, bkd, self.NITERATIONS),
            value,
            rtol=1e-12,
            atol=0.0,
        )

    def test_shape_derivatives_match_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """dI/da and dI/db by autodiff to 1e-11 relative."""
        bkd = autodiff_bkd
        a, b, x, _, in_a, in_b, _ = _reference_columns(bkd)

        def cdf_in_a(s: Array) -> Array:
            return regularized_incomplete_beta(s, b, x, bkd, self.NITERATIONS)

        def cdf_in_b(s: Array) -> Array:
            return regularized_incomplete_beta(a, s, x, bkd, self.NITERATIONS)

        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(cdf_in_a, a)), in_a, rtol=1e-11, atol=0.0
        )
        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(cdf_in_b, b)), in_b, rtol=1e-11, atol=0.0
        )

    def test_second_shape_derivative_matches_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d2I/da2 by autodiff to 1e-8 of |dI/da| (torch's trigamma is
        accurate to about 5e-10 relative, and d2I/da2 passes near zero)."""
        bkd = autodiff_bkd
        a, b, x, _, first, _, second = _reference_columns(bkd)

        def total(s: Array) -> Array:
            # Each I depends on its own a only: the Hessian is diagonal.
            return bkd.sum(regularized_incomplete_beta(s, b, x, bkd, self.NITERATIONS))

        computed = bkd.hvp(total, a, bkd.ones_like(a))
        scaled_error = bkd.abs(computed - second) / bkd.abs(first)
        bkd.assert_allclose(scaled_error, bkd.zeros_like(scaled_error), atol=1e-8)

    def test_sample_derivative_is_pdf(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d cdf / dx is the pdf, to 1e-12, for shapes below and above
        one and a large/small pair, on [0, 1] and on [-1, 3]."""
        bkd = autodiff_bkd
        for alpha, beta in ((0.4, 0.6), (2.0, 3.0), (20.0, 30.0), (1000.0, 0.5)):
            for lb, ub in ((0.0, 1.0), (-1.0, 3.0)):
                dist = BetaMarginal(alpha, beta, bkd, lb=lb, ub=ub)
                mean = alpha / (alpha + beta)
                t = bkd.asarray([[0.01, 0.3, mean, 0.7, 0.995]])
                samples = lb + (ub - lb) * t
                bkd.assert_allclose(
                    _grad_of_sum(bkd, dist.cdf, samples),
                    dist.pdf(samples),
                    rtol=1e-12,
                )

    def test_parameter_derivatives_through_the_marginal(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """The hyperparameters are log(alpha) and log(beta), so
        d cdf / d log(alpha) = a dI/da and d cdf / d log(beta) = b dI/db,
        against the mpmath table, for shapes 0.2 and 20 (the quadrature
        failed below 1)."""
        bkd = autodiff_bkd
        rows = [
            row
            for row in BETA_CDF_REFERENCE
            if row[0] in (0.2, 20.0) and row[1] in (0.5, 20.0)
        ]
        assert rows
        for alpha, beta, x, _, in_a, in_b, _ in rows:
            dist = BetaMarginal(alpha, beta, bkd)
            sample = bkd.asarray([[x]])

            def cdf(params: Array, dist: BetaMarginal[Array] = dist) -> Array:
                dist.hyp_list().set_active_values(params)
                return bkd.flatten(dist.cdf(sample))

            params = dist.hyp_list().get_active_values()
            jacobian = bkd.jacobian(cdf, params)
            dist.hyp_list().set_active_values(params)
            bkd.assert_allclose(
                jacobian, bkd.asarray([[alpha * in_a, beta * in_b]]), rtol=1e-11
            )

    def test_gradients_finite_at_switch_and_ends(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """No NaN or inf in the gradient at the support ends (where the CDF
        is 0 and 1 and its unused branch runs at a safe point), at the
        continued fraction's switch point (a + 1) / (a + b + 2) and on
        either side of it."""
        bkd = autodiff_bkd
        for alpha, beta in ((0.3, 0.7), (2.0, 5.0), (50.0, 0.4)):
            dist = BetaMarginal(alpha, beta, bkd)
            switch = (alpha + 1.0) / (alpha + beta + 2.0)
            samples = bkd.asarray([[0.0, switch - 1e-12, switch, switch + 1e-12, 1.0]])
            in_x = _grad_of_sum(bkd, dist.cdf, samples)

            def total(params: Array, dist: BetaMarginal[Array] = dist) -> Array:
                dist.hyp_list().set_active_values(params)
                return bkd.reshape(bkd.sum(dist.cdf(samples)), (1,))

            params = dist.hyp_list().get_active_values()
            in_params = bkd.jacobian(total, params)
            dist.hyp_list().set_active_values(params)
            assert bkd.to_bool(bkd.all(bkd.isfinite(in_x)))
            assert bkd.to_bool(bkd.all(bkd.isfinite(in_params)))

    def test_max_shape(self, bkd: Backend[Array]) -> None:
        """A shape above max_shape (default 1000) raises, for either
        shape; raising max_shape admits it."""
        with pytest.raises(ValueError, match="max_shape"):
            BetaMarginal(1500.0, 2.0, bkd)
        with pytest.raises(ValueError, match="max_shape"):
            BetaMarginal(2.0, 50.0, bkd, max_shape=10.0)
        dist = BetaMarginal(1500.0, 2.0, bkd, max_shape=2000.0)
        x = [0.995, 0.999]
        bkd.assert_allclose(
            dist.cdf(bkd.asarray([x])),
            bkd.asarray([stats.beta(1500.0, 2.0).cdf(x)]),
            rtol=1e-11,
        )

    def test_shape_accessors_keep_the_graph(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """alpha() and beta() differentiate in the log hyperparameters:
        the Jacobian of (alpha, beta) in (log alpha, log beta) is
        diag(alpha, beta)."""
        bkd = autodiff_bkd
        dist = BetaMarginal(0.4, 20.0, bkd)

        def shapes(params: Array) -> Array:
            dist.hyp_list().set_active_values(params)
            return bkd.concatenate([dist.alpha(), dist.beta()])

        params = dist.hyp_list().get_active_values()
        jacobian = bkd.jacobian(shapes, params)
        dist.hyp_list().set_active_values(params)
        bkd.assert_allclose(jacobian, bkd.diag(bkd.asarray([0.4, 20.0])), rtol=1e-12)

    def test_iterations_for_max_shape(self) -> None:
        """73 at 100, 128 at the default 1000; positive only."""
        assert iterations_for_max_shape(100.0) == 73
        assert iterations_for_max_shape(1000.0) == 128
        with pytest.raises(ValueError):
            iterations_for_max_shape(0.0)


def _quantile_columns(
    bkd: Backend[Array], away_from_one: bool = False
) -> tuple[Array, ...]:
    """The mpmath quantile table as backend columns: a, b, p, t, dt/dp,
    dt/da, dt/db, d2t/da2.

    ``away_from_one`` keeps the rows with ``1 - t > 1e-8``. Closer to 1 a
    float64 ``t`` holds ``1 - t`` only to ``eps`` absolutely, so the
    derivatives, taken at that ``t``, are off by about ``eps / (1 - t)``
    relative (2.5e-9 at ``1 - t = 3e-13``, Beta(200, 0.2), p = 0.99); the
    table's come from the exact ``1 - t``. Its values are still checked."""
    rows = [
        row for row in BETA_QUANTILE_REFERENCE if not away_from_one or row[3] < 1 - 1e-8
    ]
    return tuple(bkd.asarray(list(column)) for column in zip(*rows))


class TestBetaQuantile:
    """The quantile, SciPy's value moved by one Halley step on the backend
    CDF, against mpmath (60 digits) for shapes (a, b) in
    {0.2, 0.5, 1, 2, 20, 200}^2 and p from 1e-12 to 1 - 1e-12. The
    quantile it replaced cut the torch graph (requires_grad=False)."""

    NITERATIONS = iterations_for_max_shape(1000.0)

    def _quantile(self, a: Array, b: Array, probs: Array, bkd: Backend[Array]) -> Array:
        return inverse_regularized_incomplete_beta(a, b, probs, bkd, self.NITERATIONS)

    def test_values_match_mpmath(self, bkd: Backend[Array]) -> None:
        a, b, probs, t, _, _, _, _ = _quantile_columns(bkd)
        bkd.assert_allclose(self._quantile(a, b, probs, bkd), t, rtol=1e-13)

    def test_ends(self, autodiff_bkd: AutodiffBackend[Array]) -> None:
        """p = 0 and 1 give 0 and 1, with zero derivatives."""
        bkd = autodiff_bkd
        a = bkd.asarray([0.4, 0.4, 5.0, 5.0])
        b = bkd.asarray([0.6, 0.6, 2.0, 2.0])
        probs = bkd.asarray([0.0, 1.0, 0.0, 1.0])
        bkd.assert_allclose(
            self._quantile(a, b, probs, bkd), bkd.asarray([0.0, 1.0, 0.0, 1.0])
        )

        def quantile(s: Array) -> Array:
            return self._quantile(s, b, probs, bkd)

        bkd.assert_allclose(bkd.jacobian(quantile, a), bkd.zeros((4, 4)))

    def test_probability_derivative_is_inverse_density(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        bkd = autodiff_bkd
        a, b, probs, _, in_p, _, _, _ = _quantile_columns(bkd, away_from_one=True)

        def quantile(p: Array) -> Array:
            return self._quantile(a, b, p, bkd)

        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(quantile, probs)), in_p, rtol=1e-12, atol=0.0
        )

    def test_shape_derivatives_match_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """dt/da = -I_a / f and dt/db = -I_b / f."""
        bkd = autodiff_bkd
        a, b, probs, _, _, in_a, in_b, _ = _quantile_columns(bkd, away_from_one=True)

        def quantile_in_a(s: Array) -> Array:
            return self._quantile(s, b, probs, bkd)

        def quantile_in_b(s: Array) -> Array:
            return self._quantile(a, s, probs, bkd)

        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(quantile_in_a, a)), in_a, rtol=1e-11, atol=0.0
        )
        bkd.assert_allclose(
            bkd.diag(bkd.jacobian(quantile_in_b, b)), in_b, rtol=1e-11, atol=0.0
        )

    def test_second_shape_derivative_matches_mpmath(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d2t/da2 to 1e-8 of |dt/da| (torch's trigamma, as for the CDF).
        A Newton step in place of the Halley step loses the term
        -f_t I_a^2 / f^3 and fails this."""
        bkd = autodiff_bkd
        a, b, probs, _, _, first, _, second = _quantile_columns(bkd, away_from_one=True)

        def total(s: Array) -> Array:
            # Each quantile depends on its own shape: the Hessian is diagonal.
            return bkd.sum(self._quantile(s, b, probs, bkd))

        computed = bkd.hvp(total, a, bkd.ones_like(a))
        scaled_error = bkd.abs(computed - second) / bkd.abs(first)
        bkd.assert_allclose(scaled_error, bkd.zeros_like(scaled_error), atol=1e-8)

    def test_reparameterized_loss_through_the_marginal(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """A VI-style loss L = sum_i invcdf(p_i) on [lb, ub] = [-1, 3] in
        the hyperparameters (log a, log b): dL/dlog a = 4 a sum t',
        dL/dlog b = 4 b sum t_b, and the Hessian's first entry is
        4 (a^2 sum t'' + a sum t'), from the mpmath table."""
        bkd = autodiff_bkd
        for alpha, beta in ((0.5, 2.0), (20.0, 0.2)):
            # Away from t = 1, as for _quantile_columns(away_from_one=True)
            rows = [
                row
                for row in BETA_QUANTILE_REFERENCE
                if row[0] == alpha and row[1] == beta and row[3] < 1 - 1e-8
            ]
            dist = BetaMarginal(alpha, beta, bkd, lb=-1.0, ub=3.0)
            probs = bkd.asarray([[row[2] for row in rows]])
            in_a = sum(row[5] for row in rows)
            in_b = sum(row[6] for row in rows)
            second = sum(row[7] for row in rows)

            def loss(params: Array, dist: BetaMarginal[Array] = dist) -> Array:
                dist.hyp_list().set_active_values(params)
                return bkd.sum(dist.invcdf(probs))

            def loss_1d(params: Array, dist: BetaMarginal[Array] = dist) -> Array:
                return bkd.reshape(loss(params, dist), (1,))

            params = dist.hyp_list().get_active_values()
            gradient = bkd.jacobian(loss_1d, params)
            column = bkd.hvp(loss, params, bkd.asarray([1.0, 0.0]))
            dist.hyp_list().set_active_values(params)
            bkd.assert_allclose(
                gradient,
                bkd.asarray([[4.0 * alpha * in_a, 4.0 * beta * in_b]]),
                rtol=1e-11,
            )
            bkd.assert_allclose(
                column[:1],
                bkd.asarray([4.0 * (alpha**2 * second + alpha * in_a)]),
                rtol=1e-8,
            )

    def test_changed_parameters_give_new_quantiles(self, bkd: Backend[Array]) -> None:
        """invcdf follows a change of the hyperparameters after
        construction, on [lb, ub] = [2, 5]."""
        rows = [
            row
            for row in BETA_QUANTILE_REFERENCE
            if (row[0], row[1]) in ((0.2, 0.5), (20.0, 200.0))
        ]
        dist = BetaMarginal(2.0, 3.0, bkd, lb=2.0, ub=5.0)
        for alpha, beta, prob, t, _, _, _, _ in rows:
            dist.hyp_list().set_values(bkd.log(bkd.asarray([alpha, beta])))
            bkd.assert_allclose(
                dist.invcdf(bkd.asarray([[prob]])),
                bkd.asarray([[2.0 + 3.0 * t]]),
                rtol=1e-13,
            )
