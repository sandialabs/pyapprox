"""Tests for ConditionalBeta distribution.

Tests validate:
1. logpdf values against scipy
2. rvs sampling statistics
3. jacobian_wrt_x with DerivativeChecker
4. jacobian_wrt_params with DerivativeChecker
5. Torch autograd compatibility
6. Bounds support with various [lb, ub] configurations
"""

import math

import numpy as np
import pytest
from scipy import stats

from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.functions.fromcallable.jacobian import (
    FunctionWithJacobianFromCallable,
)
from pyapprox.multiindex import compute_hyperbolic_indices
from pyapprox.probability.conditional.beta import ConditionalBeta
from pyapprox.probability.univariate import UniformMarginal
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import BasisExpansion
from pyapprox.surrogates.affine.marginal_bases import create_bases_1d
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.beta_quantile_reference import BETA_QUANTILE_REFERENCE

# Test configurations for bounds: (name, lb, ub)
COND_BETA_BOUNDS_CONFIGS = [
    ("canonical", 0.0, 1.0),
    ("scaled_02", 0.0, 2.0),
    ("shifted_25", 2.0, 5.0),
    ("negative", -1.0, 3.0),
    ("wide", -10.0, 10.0),
]


def _create_basis_expansion(
    bkd, nvars: int, max_level: int, nqoi: int = 1
) -> BasisExpansion:
    """Helper to create a Legendre basis expansion."""
    marginals = [UniformMarginal(-1.0, 1.0, bkd) for _ in range(nvars)]
    bases_1d = create_bases_1d(marginals, bkd)
    indices = compute_hyperbolic_indices(nvars, max_level, 1.0, bkd)
    basis = OrthonormalPolynomialBasis(bases_1d, bkd, indices)
    return BasisExpansion(basis, bkd, nqoi=nqoi)


def _create_conditional_beta(bkd, nvars: int, max_level: int = 2) -> ConditionalBeta:
    """Helper to create a ConditionalBeta with polynomial parameter functions."""
    log_alpha_func = _create_basis_expansion(bkd, nvars, max_level, nqoi=1)
    log_beta_func = _create_basis_expansion(bkd, nvars, max_level, nqoi=1)

    # Set random coefficients, but ensure reasonable log values (e.g., -1 to 2)
    # This gives alpha, beta in range (exp(-1), exp(2)) = (0.37, 7.4)
    np.random.seed(42)
    log_alpha_func.set_coefficients(
        bkd.asarray(0.5 + 0.5 * np.random.randn(log_alpha_func.nterms(), 1))
    )
    log_beta_func.set_coefficients(
        bkd.asarray(0.5 + 0.5 * np.random.randn(log_beta_func.nterms(), 1))
    )

    return ConditionalBeta(log_alpha_func, log_beta_func, bkd)


class TestConditionalBeta:
    """Test ConditionalBeta distribution."""

    def test_basic_properties(self, bkd):
        """Test basic properties of ConditionalBeta."""
        cond = _create_conditional_beta(bkd, nvars=2)

        assert cond.nvars() == 2
        assert cond.nqoi() == 1
        assert hasattr(cond, "hyp_list")
        assert hasattr(cond, "logpdf_jacobian_wrt_x")
        assert hasattr(cond, "logpdf_jacobian_wrt_params")

    def test_logpdf_shape(self, bkd):
        """Test logpdf output shape."""
        cond = _create_conditional_beta(bkd, nvars=2)

        nsamples = 5
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, nsamples)))
        y = bkd.asarray(np.random.uniform(0.1, 0.9, (1, nsamples)))  # Must be in (0, 1)

        log_probs = cond.logpdf(x, y)
        assert log_probs.shape == (1, nsamples)

    def test_logpdf_values_against_scipy(self, bkd):
        """Test logpdf values match scipy for constant parameter functions."""
        # Create constant functions (degree-0 polynomial)
        log_alpha_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)

        # Set constant values: alpha=2.5, beta=3.0
        alpha_val = 2.5
        beta_val = 3.0
        log_alpha_func.set_coefficients(bkd.asarray([[np.log(alpha_val)]]))
        log_beta_func.set_coefficients(bkd.asarray([[np.log(beta_val)]]))

        cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd)

        # Test at several points
        np.random.seed(42)
        nsamples = 10
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (1, nsamples)))
        y = bkd.asarray(np.random.uniform(0.1, 0.9, (1, nsamples)))

        log_probs = cond.logpdf(x, y)

        # Compare with scipy
        scipy_log_probs = stats.beta.logpdf(
            bkd.to_numpy(y[0, :]), a=alpha_val, b=beta_val
        )

        bkd.assert_allclose(log_probs[0, :], bkd.asarray(scipy_log_probs), rtol=1e-10)

    def test_rvs_shape(self, bkd):
        """Test rvs output shape."""
        cond = _create_conditional_beta(bkd, nvars=2)

        nsamples = 10
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, nsamples)))

        np.random.seed(42)
        samples = cond.rvs(x)
        assert samples.shape == (1, nsamples)
        # All samples should be in (0, 1)
        samples_np = bkd.to_numpy(samples)
        assert np.all(samples_np > 0)
        assert np.all(samples_np < 1)

    def test_rvs_statistics(self, bkd):
        """Test rvs generates samples with correct mean."""
        # Create constant functions
        log_alpha_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)

        alpha_val = 2.0
        beta_val = 5.0
        log_alpha_func.set_coefficients(bkd.asarray([[np.log(alpha_val)]]))
        log_beta_func.set_coefficients(bkd.asarray([[np.log(beta_val)]]))

        cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd)

        # Generate many samples for all same conditioning point
        nsamples = 10000
        x = bkd.zeros((1, nsamples))

        np.random.seed(42)
        samples = cond.rvs(x)

        bkd.assert_allclose(
            bkd.asarray([bkd.mean(samples)]),
            bkd.asarray([alpha_val / (alpha_val + beta_val)]),
            atol=0.02,
        )

    def test_logpdf_jacobian_wrt_x_derivative_checker(self, bkd):
        """Test logpdf_jacobian_wrt_x using DerivativeChecker."""
        cond = _create_conditional_beta(bkd, nvars=2, max_level=2)

        # Fix a y value
        np.random.seed(42)
        y = bkd.asarray([[0.4]])  # Must be in (0, 1)

        # Wrap as function of x
        def fun(x):
            return cond.logpdf(x, y).T  # (1, nqoi=1)

        def jacobian_func(x):
            return cond.logpdf_jacobian_wrt_x(x, y)  # (1, nvars)

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1,
            nvars=cond.nvars(),
            fun=fun,
            jacobian=jacobian_func,
            bkd=bkd,
        )

        checker = DerivativeChecker(function_obj)
        sample = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, 1)))
        errors = checker.check_derivatives(sample, verbosity=0)

        jac_error = checker.error_ratio(errors[0])
        assert float(jac_error) < 1e-6

    def test_logpdf_jacobian_wrt_params_derivative_checker(self, bkd):
        """Test logpdf_jacobian_wrt_params using DerivativeChecker."""
        cond = _create_conditional_beta(bkd, nvars=2, max_level=2)

        # Fix x and y values
        np.random.seed(42)
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, 1)))
        y = bkd.asarray([[0.4]])  # Must be in (0, 1)

        nactive = cond.nparams()

        # Wrap as function of params
        def fun(params):
            cond.hyp_list().set_active_values(params[:, 0])
            # Sync both funcs from hyp_list
            cond._log_alpha_func.sync_params()
            cond._log_beta_func.sync_params()
            return cond.logpdf(x, y).T  # (1, 1)

        def jacobian_func(params):
            cond.hyp_list().set_active_values(params[:, 0])
            cond._log_alpha_func.sync_params()
            cond._log_beta_func.sync_params()
            jac = cond.logpdf_jacobian_wrt_params(x, y)  # (1, nactive)
            return jac  # (nqoi=1, nactive)

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1,
            nvars=nactive,
            fun=fun,
            jacobian=jacobian_func,
            bkd=bkd,
        )

        checker = DerivativeChecker(function_obj)
        params = cond.hyp_list().get_active_values()
        sample_params = bkd.reshape(params, (nactive, 1))
        errors = checker.check_derivatives(sample_params, verbosity=0)

        jac_error = checker.error_ratio(errors[0])
        assert float(jac_error) < 5e-6

    def test_reparameterize_shape(self, bkd):
        """Test reparameterize output shape."""
        cond = _create_conditional_beta(bkd, nvars=2)

        nsamples = 5
        np.random.seed(42)
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, nsamples)))
        base = bkd.asarray(np.random.uniform(0.0, 1.0, (1, nsamples)))

        z = cond.reparameterize(x, base)
        assert z.shape == (1, nsamples)

    def test_reparameterize_in_bounds(self, bkd):
        """Test reparameterize produces samples in [lb, ub]."""
        cond = _create_conditional_beta(bkd, nvars=2)

        nsamples = 100
        np.random.seed(42)
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, nsamples)))
        base = bkd.asarray(np.random.uniform(0.01, 0.99, (1, nsamples)))

        z = cond.reparameterize(x, base)
        z_np = bkd.to_numpy(z)
        assert np.all(z_np >= cond.lower())
        assert np.all(z_np <= cond.upper())

    def test_kl_divergence_vs_analytical(self, bkd):
        """Test KL matches BetaMarginal.kl_divergence for constant params."""
        alpha_val, beta_val = 2.5, 3.0
        log_alpha_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_alpha_func.set_coefficients(bkd.asarray([[np.log(alpha_val)]]))
        log_beta_func.set_coefficients(bkd.asarray([[np.log(beta_val)]]))
        cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd)

        prior = BetaMarginal(1.0, 1.0, bkd)  # Uniform prior
        x = bkd.asarray([[0.0, 0.5, -0.5]])
        kl = cond.kl_divergence(x, prior)
        assert kl.shape == (1, 3)

        # Reference: BetaMarginal KL
        q = BetaMarginal(alpha_val, beta_val, bkd)
        kl_ref = q.kl_divergence(prior)
        kl_ref_val = float(bkd.to_numpy(bkd.atleast_1d(kl_ref))[0])
        bkd.assert_allclose(
            kl,
            bkd.reshape(bkd.asarray([kl_ref_val]), (1, 1)) * bkd.ones((1, 3)),
            rtol=1e-10,
        )

    def test_kl_self_is_zero(self, bkd):
        """KL(q || q) = 0 when params match the prior."""
        alpha_val, beta_val = 2.0, 5.0
        log_alpha_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_alpha_func.set_coefficients(bkd.asarray([[np.log(alpha_val)]]))
        log_beta_func.set_coefficients(bkd.asarray([[np.log(beta_val)]]))
        cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd)

        prior = BetaMarginal(alpha_val, beta_val, bkd)
        x = bkd.asarray([[0.0, 0.5]])
        kl = cond.kl_divergence(x, prior)
        bkd.assert_allclose(kl, bkd.zeros((1, 2)), atol=1e-12)

    def test_base_distribution_is_uniform(self, bkd):
        """base_distribution returns U(0, 1)."""
        cond = _create_conditional_beta(bkd, nvars=1)

        base = cond.base_distribution()
        assert isinstance(base, UniformMarginal)

    def test_validation_errors(self, bkd):
        """Test input validation raises appropriate errors."""
        cond = _create_conditional_beta(bkd, nvars=2)

        # x wrong shape (1D)
        x_1d = bkd.asarray(np.random.randn(2))
        y = bkd.asarray([[0.5]])
        with pytest.raises(ValueError):
            cond.logpdf(x_1d, y)

        # y wrong shape (1D)
        x = bkd.asarray(np.random.randn(2, 1))
        y_1d = bkd.asarray([0.5])
        with pytest.raises(ValueError):
            cond.logpdf(x, y_1d)

        # Mismatched sample counts
        x = bkd.asarray(np.random.randn(2, 3))
        y = bkd.asarray(np.random.uniform(0.1, 0.9, (1, 5)))
        with pytest.raises(ValueError):
            cond.logpdf(x, y)

    def test_logpdf_jacobian_wrt_params_autograd(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """Verify logpdf_jacobian_wrt_params matches autodiff."""
        bkd = autodiff_bkd
        cond = _create_conditional_beta(bkd, nvars=2, max_level=2)

        # Fix x and y values
        np.random.seed(42)
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, 3)))
        y = bkd.asarray(np.random.uniform(0.1, 0.9, (1, 3)))

        # Get analytical jacobian
        analytical_jac = cond.logpdf_jacobian_wrt_params(x, y)

        # Get autodiff jacobian
        def logpdf_from_params(params: Array) -> Array:
            cond.hyp_list().set_active_values(params)
            cond._log_alpha_func.sync_params()
            cond._log_beta_func.sync_params()
            return bkd.flatten(cond.logpdf(x, y))

        params = cond.hyp_list().get_active_values()
        autodiff_jac = bkd.jacobian(logpdf_from_params, params)

        bkd.assert_allclose(analytical_jac, autodiff_jac, rtol=1e-10)


def _constant_conditional_beta(
    bkd: Backend[Array], alpha: float, beta: float, lb: float, ub: float
) -> ConditionalBeta[Array]:
    """A ConditionalBeta whose degree-0 expansions (the orthonormal
    Legendre polynomial of degree 0 is 1) give log alpha and log beta as
    their single coefficients."""
    log_alpha_func = _create_basis_expansion(bkd, 1, 0, nqoi=1)
    log_beta_func = _create_basis_expansion(bkd, 1, 0, nqoi=1)
    log_alpha_func.set_coefficients(bkd.asarray([[math.log(alpha)]]))
    log_beta_func.set_coefficients(bkd.asarray([[math.log(beta)]]))
    return ConditionalBeta(log_alpha_func, log_beta_func, bkd, lb=lb, ub=ub)


class TestConditionalBetaReparameterize:
    """reparameterize is BetaMarginal's quantile with per-sample shapes,
    against mpmath (60 digits). It replaced a one-Newton-step inverse of
    a 50-point quadrature CDF (off by up to 1.8e-2 for shapes below 1)
    clipped to [1e-8, 1 - 1e-8]."""

    SHAPES = ((0.5, 2.0), (20.0, 0.2), (2.0, 20.0))

    def _rows(self, alpha: float, beta: float) -> list[tuple[float, ...]]:
        # Rows with 1 - t > 1e-8: closer to 1 a float64 t holds 1 - t
        # only to eps absolutely, so its derivatives are off by about
        # eps / (1 - t) (test_univariate_beta's _quantile_columns).
        rows = [
            row
            for row in BETA_QUANTILE_REFERENCE
            if row[0] == alpha and row[1] == beta and row[3] < 1 - 1e-8
        ]
        assert rows
        return rows

    def test_values_match_mpmath(self, bkd: Backend[Array]) -> None:
        """Samples to 1e-13 relative on [lb, ub] = [-1, 3]."""
        for alpha, beta in self.SHAPES:
            rows = self._rows(alpha, beta)
            cond = _constant_conditional_beta(bkd, alpha, beta, -1.0, 3.0)
            base = bkd.asarray([[row[2] for row in rows]])
            x = bkd.zeros((1, len(rows)))
            expected = bkd.asarray([[-1.0 + 4.0 * row[3] for row in rows]])
            bkd.assert_allclose(cond.reparameterize(x, base), expected, rtol=1e-13)

    def test_parameter_gradient_is_the_implicit_one(
        self, autodiff_bkd: AutodiffBackend[Array]
    ) -> None:
        """d sample / d log alpha = 4 alpha dt/da and d sample / d log beta
        = 4 beta dt/db (the implicit-function derivatives, from the mpmath
        table), on [lb, ub] = [-1, 3]."""
        bkd = autodiff_bkd
        for alpha, beta in self.SHAPES:
            rows = self._rows(alpha, beta)
            cond = _constant_conditional_beta(bkd, alpha, beta, -1.0, 3.0)
            base = bkd.asarray([[row[2] for row in rows]])
            x = bkd.zeros((1, len(rows)))

            def samples(params: Array, cond: ConditionalBeta[Array] = cond) -> Array:
                cond.hyp_list().set_active_values(params)
                return bkd.flatten(cond.reparameterize(x, base))

            params = cond.hyp_list().get_active_values()
            jacobian = bkd.jacobian(samples, params)
            cond.hyp_list().set_active_values(params)
            expected = bkd.asarray(
                [[4.0 * alpha * row[5], 4.0 * beta * row[6]] for row in rows]
            )
            bkd.assert_allclose(jacobian, expected, rtol=1e-11)

    def test_base_ends_give_support_ends(self, bkd: Backend[Array]) -> None:
        cond = _constant_conditional_beta(bkd, 0.5, 2.0, 2.0, 5.0)
        base = bkd.asarray([[0.0, 1.0]])
        bkd.assert_allclose(
            cond.reparameterize(bkd.zeros((1, 2)), base), bkd.asarray([[2.0, 5.0]])
        )

    def test_logpdf_at_support_ends(self, bkd: Backend[Array]) -> None:
        """At an end whose exponent is zero the density is finite: Beta(1, 3)
        at y = 0 and Beta(3, 1) at y = 1 have density 3, as in SciPy."""
        for alpha, beta, y in ((1.0, 3.0, 0.0), (3.0, 1.0, 1.0)):
            cond = _constant_conditional_beta(bkd, alpha, beta, 0.0, 1.0)
            bkd.assert_allclose(
                cond.logpdf(bkd.zeros((1, 1)), bkd.asarray([[y]])),
                bkd.asarray([[stats.beta(alpha, beta).logpdf(y)]]),
                rtol=1e-13,
            )


class TestConditionalBetaBounded:
    """Parametrized tests for ConditionalBeta with various bounds."""

    def _create_conditional_beta_with_bounds(
        self, bkd, nvars: int, lb: float, ub: float, max_level: int = 2
    ) -> ConditionalBeta:
        """Helper to create a ConditionalBeta with bounds."""
        log_alpha_func = _create_basis_expansion(bkd, nvars, max_level, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars, max_level, nqoi=1)

        np.random.seed(42)
        log_alpha_func.set_coefficients(
            bkd.asarray(0.5 + 0.5 * np.random.randn(log_alpha_func.nterms(), 1))
        )
        log_beta_func.set_coefficients(
            bkd.asarray(0.5 + 0.5 * np.random.randn(log_beta_func.nterms(), 1))
        )

        return ConditionalBeta(log_alpha_func, log_beta_func, bkd, lb=lb, ub=ub)

    @pytest.mark.parametrize("name,lb,ub", COND_BETA_BOUNDS_CONFIGS)
    def test_bounds_accessors(self, bkd, name: str, lb: float, ub: float) -> None:
        """Test bounds accessor methods."""
        cond = self._create_conditional_beta_with_bounds(bkd, nvars=1, lb=lb, ub=ub)
        bkd.assert_allclose(bkd.asarray([cond.lower()]), bkd.asarray([lb]), atol=1e-10)
        bkd.assert_allclose(bkd.asarray([cond.upper()]), bkd.asarray([ub]), atol=1e-10)
        lower, upper = cond.bounds()
        bkd.assert_allclose(
            bkd.asarray([lower, upper]), bkd.asarray([lb, ub]), atol=1e-10
        )

    @pytest.mark.parametrize("name,lb,ub", COND_BETA_BOUNDS_CONFIGS)
    def test_logpdf_matches_scipy_bounded(
        self, bkd, name: str, lb: float, ub: float
    ) -> None:
        """Test logpdf matches scipy with loc/scale for constant alpha/beta."""
        scale = ub - lb

        # Create constant functions (degree-0 polynomial)
        log_alpha_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)

        alpha_val = 2.5
        beta_val = 3.0
        log_alpha_func.set_coefficients(bkd.asarray([[np.log(alpha_val)]]))
        log_beta_func.set_coefficients(bkd.asarray([[np.log(beta_val)]]))

        cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd, lb=lb, ub=ub)

        np.random.seed(42)
        nsamples = 10
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (1, nsamples)))
        # y values in [lb, ub]
        y_vals = lb + 0.1 * scale + 0.8 * scale * np.random.uniform(0, 1, nsamples)
        y = bkd.asarray(y_vals.reshape(1, -1))

        log_probs = cond.logpdf(x, y)

        # Compare with scipy (using loc/scale)
        scipy_log_probs = stats.beta.logpdf(
            bkd.to_numpy(y[0, :]), a=alpha_val, b=beta_val, loc=lb, scale=scale
        )

        bkd.assert_allclose(log_probs[0, :], bkd.asarray(scipy_log_probs), rtol=1e-10)

    @pytest.mark.parametrize("name,lb,ub", COND_BETA_BOUNDS_CONFIGS)
    def test_rvs_in_bounds(self, bkd, name: str, lb: float, ub: float) -> None:
        """Test rvs produces samples in [lb, ub]."""
        cond = self._create_conditional_beta_with_bounds(bkd, nvars=1, lb=lb, ub=ub)

        np.random.seed(42)
        nsamples = 1000
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (1, nsamples)))
        samples = cond.rvs(x)

        samples_np = bkd.to_numpy(samples)
        assert np.all(samples_np >= lb)
        assert np.all(samples_np <= ub)

    @pytest.mark.parametrize("name,lb,ub", COND_BETA_BOUNDS_CONFIGS)
    def test_rvs_statistics_bounded(self, bkd, name: str, lb: float, ub: float) -> None:
        """Test rvs generates samples with correct mean for bounded domain."""
        scale = ub - lb

        # Create constant functions
        log_alpha_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)
        log_beta_func = _create_basis_expansion(bkd, nvars=1, max_level=0, nqoi=1)

        alpha_val = 2.0
        beta_val = 5.0
        log_alpha_func.set_coefficients(bkd.asarray([[np.log(alpha_val)]]))
        log_beta_func.set_coefficients(bkd.asarray([[np.log(beta_val)]]))

        cond = ConditionalBeta(log_alpha_func, log_beta_func, bkd, lb=lb, ub=ub)

        nsamples = 10000
        x = bkd.zeros((1, nsamples))

        np.random.seed(42)
        samples = cond.rvs(x)

        expected_mean = lb + scale * alpha_val / (alpha_val + beta_val)
        bkd.assert_allclose(
            bkd.asarray([bkd.mean(samples)]),
            bkd.asarray([expected_mean]),
            atol=0.05 * scale,
        )

    @pytest.mark.parametrize("name,lb,ub", COND_BETA_BOUNDS_CONFIGS)
    def test_logpdf_jacobian_wrt_x_bounded(
        self, bkd, name: str, lb: float, ub: float
    ) -> None:
        """Test logpdf_jacobian_wrt_x using DerivativeChecker for bounded domain."""
        cond = self._create_conditional_beta_with_bounds(
            bkd, nvars=2, lb=lb, ub=ub, max_level=2
        )
        scale = ub - lb

        np.random.seed(42)
        # y in (lb, ub), stay away from boundaries
        y_val = lb + 0.4 * scale
        y = bkd.asarray([[y_val]])

        def fun(x):
            return cond.logpdf(x, y).T

        def jacobian_func(x):
            return cond.logpdf_jacobian_wrt_x(x, y)

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1, nvars=cond.nvars(), fun=fun, jacobian=jacobian_func, bkd=bkd
        )

        checker = DerivativeChecker(function_obj)
        sample = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, 1)))
        errors = checker.check_derivatives(sample, verbosity=0)
        assert float(checker.error_ratio(errors[0])) < 1e-5

    @pytest.mark.parametrize("name,lb,ub", COND_BETA_BOUNDS_CONFIGS)
    def test_logpdf_jacobian_wrt_params_bounded(
        self, bkd, name: str, lb: float, ub: float
    ) -> None:
        """Test logpdf_jacobian_wrt_params using DerivativeChecker for bounded."""
        cond = self._create_conditional_beta_with_bounds(
            bkd, nvars=2, lb=lb, ub=ub, max_level=2
        )
        scale = ub - lb

        np.random.seed(42)
        x = bkd.asarray(np.random.uniform(-0.9, 0.9, (2, 1)))
        y_val = lb + 0.4 * scale
        y = bkd.asarray([[y_val]])

        nactive = cond.nparams()

        def fun(params):
            cond.hyp_list().set_active_values(params[:, 0])
            cond._log_alpha_func.sync_params()
            cond._log_beta_func.sync_params()
            return cond.logpdf(x, y).T

        def jacobian_func(params):
            cond.hyp_list().set_active_values(params[:, 0])
            cond._log_alpha_func.sync_params()
            cond._log_beta_func.sync_params()
            jac = cond.logpdf_jacobian_wrt_params(x, y)
            return jac

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1, nvars=nactive, fun=fun, jacobian=jacobian_func, bkd=bkd
        )

        checker = DerivativeChecker(function_obj)
        params = cond.hyp_list().get_active_values()
        sample_params = bkd.reshape(params, (nactive, 1))
        errors = checker.check_derivatives(sample_params, verbosity=0)
        assert float(checker.error_ratio(errors[0])) < 1e-5


class TestConditionalBetaBoundsValidation:
    """Tests for bounds validation in ConditionalBeta."""

    def _create_simple_expansion(self, bkd) -> BasisExpansion:
        """Create a simple constant basis expansion."""
        marginals = [UniformMarginal(-1.0, 1.0, bkd)]
        bases_1d = create_bases_1d(marginals, bkd)
        indices = compute_hyperbolic_indices(1, 0, 1.0, bkd)
        basis = OrthonormalPolynomialBasis(bases_1d, bkd, indices)
        exp = BasisExpansion(basis, bkd, nqoi=1)
        exp.set_coefficients(bkd.asarray([[0.5]]))
        return exp

    def test_invalid_bounds_lb_equals_ub(self, numpy_bkd) -> None:
        """Test that lb == ub raises ValueError."""
        bkd = numpy_bkd
        log_alpha = self._create_simple_expansion(bkd)
        log_beta = self._create_simple_expansion(bkd)
        with pytest.raises(ValueError):
            ConditionalBeta(log_alpha, log_beta, bkd, lb=1.0, ub=1.0)

    def test_invalid_bounds_lb_greater_ub(self, numpy_bkd) -> None:
        """Test that lb > ub raises ValueError."""
        bkd = numpy_bkd
        log_alpha = self._create_simple_expansion(bkd)
        log_beta = self._create_simple_expansion(bkd)
        with pytest.raises(ValueError):
            ConditionalBeta(log_alpha, log_beta, bkd, lb=2.0, ub=1.0)
