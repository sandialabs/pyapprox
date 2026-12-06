"""
Tests for probability transforms.
"""

import math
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
from pyapprox.probability.protocols.distribution import MarginalProtocol
from pyapprox.probability.transforms import (
    GaussianTransform,
    IndependentGaussianTransform,
    NatafTransform,
    RosenblattTransform,
)
from pyapprox.probability.univariate import (
    GammaMarginal,
    GaussianMarginal,
)
from pyapprox.probability.univariate.scipy_continuous import ScipyContinuousMarginal
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.markers import slow_test

# TODO: should tests be split into files that mirror module structure


class TestGaussianTransform:
    """Tests for GaussianTransform."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self.uniform = ScipyContinuousMarginal(stats.uniform(0, 1), self._bkd)
        self.transform = GaussianTransform(self.uniform, self._bkd)

    def test_nvars(self) -> None:
        """Test nvars returns 1."""
        assert self.transform.nvars() == 1

    def test_median_to_zero(self) -> None:
        """Test median of uniform maps to 0 (median of normal)."""
        x = self._bkd.asarray([[0.5]])  # Shape: (1, 1) for univariate transform
        y = self.transform.map_to_canonical(x)
        expected = self._bkd.asarray([[0.0]])
        assert self._bkd.allclose(y, expected, rtol=1e-6)

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves samples."""
        x = self._bkd.asarray([[0.1, 0.3, 0.5, 0.7, 0.9]])  # Shape: (1, nsamples)
        y = self.transform.map_to_canonical(x)
        x_recovered = self.transform.map_from_canonical(y)
        assert self._bkd.allclose(x, x_recovered, rtol=1e-6)

    def test_normal_to_normal_identity(self) -> None:
        """Test normal marginal gives identity transform."""
        normal = GaussianMarginal(0.0, 1.0, self._bkd)
        transform = GaussianTransform(normal, self._bkd)

        x = self._bkd.asarray([[-1.0, 0.0, 1.0, 2.0]])  # Shape: (1, nsamples)
        y = transform.map_to_canonical(x)
        assert self._bkd.allclose(x, y, rtol=1e-5)

    def test_jacobian_chain_rule(self) -> None:
        """Test Jacobian satisfies chain rule."""
        x = self._bkd.asarray([[0.3]])  # Shape: (1, 1) for univariate transform
        y, jac_to = self.transform.map_to_canonical_with_jacobian(x)
        x_back, jac_from = self.transform.map_from_canonical_with_jacobian(y)

        # jac_to * jac_from should be close to 1
        expected = self._bkd.asarray([[1.0]])
        assert self._bkd.allclose(jac_to * jac_from, expected, rtol=1e-5)

    def test_jacobian_derivative_checker(self, bkd: Backend[Array]) -> None:
        """Test Jacobian using DerivativeChecker."""
        transform = GaussianTransform(
            ScipyContinuousMarginal(stats.uniform(0, 1), bkd), bkd
        )

        def fun(sample: Array) -> Array:
            # sample is (1, 1), transform expects (1, nsamples)
            y = transform.map_to_canonical(sample)  # Returns (1, 1)
            return y.T  # Return (nsamples, nqoi) = (1, 1)

        def jacobian(sample: Array) -> Array:
            # Return Jacobian (nqoi, nvars) = (1, 1)
            _, jac = transform.map_to_canonical_with_jacobian(sample)
            return jac  # Already (1, 1)

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=1,
            nvars=1,
            fun=fun,
            jacobian=jacobian,
            bkd=bkd,
        )

        checker = DerivativeChecker(function_obj)
        sample = bkd.asarray([[0.3]])
        errors = checker.check_derivatives(sample)
        assert float(checker.error_ratio(errors[0])) <= 5e-6

    def test_lower_tail_to_canonical(self) -> None:
        """Phi^{-1}(1e-15), against a 50-digit mpmath value."""
        y = self.transform.map_to_canonical(self._bkd.asarray([[1e-15]]))
        self._bkd.assert_allclose(
            y, self._bkd.asarray([[-7.941345326170996781]]), rtol=1e-14
        )

    def test_lower_tail_from_canonical(self) -> None:
        """Phi(-8) and Phi(-20), against 50-digit mpmath values.

        Phi's relative condition number in the lower tail is about y^2
        (400 at y = -20), so rounding y alone costs about 9e-14.
        """
        x = self.transform.map_from_canonical(self._bkd.asarray([[-8.0, -20.0]]))
        self._bkd.assert_allclose(
            x,
            self._bkd.asarray([[6.2209605742717841235e-16, 2.7536241186062336951e-89]]),
            rtol=1e-13,
        )

    def test_support_ends_map_to_infinity(self) -> None:
        """F(x) = 0 and F(x) = 1 map to -inf and +inf, unclipped."""
        y = self.transform.map_to_canonical(self._bkd.asarray([[0.0, 1.0]]))
        self._bkd.assert_allclose(
            y, self._bkd.asarray([[-math.inf, math.inf]]), rtol=0.0
        )

    def test_gamma_roundtrip(self) -> None:
        """Gamma(0.5) round trip from canonical, both tails included."""
        transform = GaussianTransform(GammaMarginal(0.5, 1.0, self._bkd), self._bkd)
        y = self._bkd.asarray(
            [[-20.0, -8.0, -1.0, 0.0, 1.0, 2.0, 8.5, 10.0, 20.0, 37.0]]
        )
        y_recovered = transform.map_to_canonical(transform.map_from_canonical(y))
        self._bkd.assert_allclose(y_recovered, y, rtol=1e-13, atol=1e-13)

    @pytest.mark.parametrize(
        "shape, x, expected",
        [
            (0.5, 50.0, 9.9311259580572164453),
            (20.0, 100.0, 9.8405502515742100421),
            (2.0, 700.0, 37.11909744373050931),
        ],
    )
    def test_upper_tail_to_canonical(
        self, shape: float, x: float, expected: float
    ) -> None:
        """y = -Phi^{-1}(Q(k, x)) far past where F(x) rounds to 1.

        mpmath references; before the survival function was used, every
        y above about 8.3 came out +inf.
        """
        transform = GaussianTransform(GammaMarginal(shape, 1.0, self._bkd), self._bkd)
        y = transform.map_to_canonical(self._bkd.asarray([[x]]))
        self._bkd.assert_allclose(y, self._bkd.asarray([[expected]]), rtol=1e-13)

    @pytest.mark.parametrize(
        "shape, x, y",
        [
            (0.5, 50.0, 9.9311259580572164453),
            (20.0, 100.0, 9.8405502515742100421),
            (2.0, 700.0, 37.11909744373050931),
        ],
    )
    def test_upper_tail_from_canonical(self, shape: float, x: float, y: float) -> None:
        """x = S^{-1}(Phi(-y)) at the mpmath y of the forward test.

        Before the inverse survival function was used, every y above
        about 8.3 gave x = inf.
        """
        transform = GaussianTransform(GammaMarginal(shape, 1.0, self._bkd), self._bkd)
        x_mapped = transform.map_from_canonical(self._bkd.asarray([[y]]))
        self._bkd.assert_allclose(x_mapped, self._bkd.asarray([[x]]), rtol=1e-13)

    def test_gaussian_identity_in_both_tails(self) -> None:
        """A standard normal marginal maps to itself out to |y| = 37."""
        transform = GaussianTransform(GaussianMarginal(0.0, 1.0, self._bkd), self._bkd)
        y = self._bkd.asarray([[-37.0, -10.0, 0.0, 10.0, 20.0, 37.0]])
        self._bkd.assert_allclose(transform.map_to_canonical(y), y, rtol=1e-14)
        self._bkd.assert_allclose(transform.map_from_canonical(y), y, rtol=1e-14)

    def test_marginal_without_sf_rejected(self) -> None:
        class _CdfOnly:
            def nvars(self) -> int:
                return 1

            def cdf(self, samples: Array) -> Array:
                return samples

            def invcdf(self, probs: Array) -> Array:
                return probs

            def logpdf(self, samples: Array) -> Array:
                return samples

        with pytest.raises(TypeError, match="sf"):
            GaussianTransform(_CdfOnly(), self._bkd)  # type: ignore[arg-type]


def _grad_of_sum(
    bkd: AutodiffBackend[Array], fun: Callable[[Array], Array], samples: Array
) -> Array:
    """Autodiff gradient of ``sum(fun(samples))`` for ``samples`` of shape
    ``(1, nsamples)``, shaped like ``samples``."""
    nsamples = samples.shape[1]

    def total(flat: Array) -> Array:
        return bkd.reshape(bkd.sum(fun(bkd.reshape(flat, (1, nsamples)))), (1,))

    return bkd.reshape(bkd.jacobian(total, bkd.flatten(samples)), (1, nsamples))


class TestGaussianTransformAutograd:
    """The computation graph survives both maps."""

    def test_to_canonical(self, torch_bkd: AutodiffBackend[Array]) -> None:
        """Autodiff dy/dx equals the returned Jacobian for Gamma(0.5)."""
        bkd = torch_bkd
        transform = GaussianTransform(GammaMarginal(0.5, 1.0, bkd), bkd)
        x = bkd.asarray([[1e-6, 0.01, 0.3, 1.0, 4.0, 50.0]])
        _, jacobian = transform.map_to_canonical_with_jacobian(x)
        bkd.assert_allclose(
            _grad_of_sum(bkd, transform.map_to_canonical, x), jacobian, rtol=1e-12
        )

    def test_from_canonical(self, torch_bkd: AutodiffBackend[Array]) -> None:
        """Autodiff dx/dy equals the returned Jacobian for Gamma(0.5)."""
        bkd = torch_bkd
        transform = GaussianTransform(GammaMarginal(0.5, 1.0, bkd), bkd)
        y = bkd.asarray([[-8.0, -1.0, 0.0, 1.0, 2.0, 9.0, 20.0]])
        _, jacobian = transform.map_from_canonical_with_jacobian(y)
        bkd.assert_allclose(
            _grad_of_sum(bkd, transform.map_from_canonical, y), jacobian, rtol=1e-12
        )


class TestIndependentGaussianTransform:
    """Tests for IndependentGaussianTransform."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self.marginals = [
            ScipyContinuousMarginal(stats.uniform(0, 1), self._bkd),
            ScipyContinuousMarginal(stats.beta(2, 5), self._bkd),
            ScipyContinuousMarginal(stats.norm(0, 1), self._bkd),
        ]
        self.transform = IndependentGaussianTransform(self.marginals, self._bkd)

    def test_nvars(self) -> None:
        """Test nvars returns correct dimension."""
        assert self.transform.nvars() == 3

    def test_marginals(self) -> None:
        """Test marginals accessor."""
        marginals = self.transform.marginals()
        assert len(marginals) == 3

    def test_map_to_canonical_shape(self) -> None:
        """Test map to canonical returns correct shape."""
        x = self._bkd.asarray([[0.5, 0.3], [0.4, 0.2], [0.0, 1.0]])
        y = self.transform.map_to_canonical(x)
        assert y.shape == (3, 2)

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves samples."""
        x = self._bkd.asarray([[0.3, 0.7], [0.2, 0.6], [-1.0, 1.0]])
        y = self.transform.map_to_canonical(x)
        x_recovered = self.transform.map_from_canonical(y)
        assert self._bkd.allclose(x, x_recovered, rtol=1e-5)

    def test_jacobian_shape(self) -> None:
        """Test Jacobian has correct shape."""
        x = self._bkd.asarray([[0.5, 0.3], [0.4, 0.2], [0.0, 1.0]])
        _, jacobian = self.transform.map_to_canonical_with_jacobian(x)
        assert jacobian.shape == (3, 2)

    def test_log_det_jacobian_shape(self) -> None:
        """Test log determinant has correct shape."""
        x = self._bkd.asarray([[0.5, 0.3], [0.4, 0.2], [0.0, 1.0]])
        log_det = self.transform.log_det_jacobian_to_canonical(x)
        # log_det_jacobian returns (1, nsamples)
        assert log_det.shape == (1, 2)

    def test_normal_component_identity(self) -> None:
        """Test normal component is identity transform."""
        x = self._bkd.asarray([[0.5], [0.4], [0.5]])
        y = self.transform.map_to_canonical(x)
        assert self._bkd.allclose(y[2], x[2], rtol=1e-5)

    def test_jacobian_derivative_checker(self, bkd: Backend[Array]) -> None:
        """Test Jacobian using DerivativeChecker."""
        transform = IndependentGaussianTransform(
            [
                ScipyContinuousMarginal(stats.uniform(0, 1), bkd),
                ScipyContinuousMarginal(stats.beta(2, 5), bkd),
                ScipyContinuousMarginal(stats.norm(0, 1), bkd),
            ],
            bkd,
        )
        nvars = transform.nvars()

        def fun(sample: Array) -> Array:
            # sample is (nvars, 1), output is (nvars, 1)
            x = bkd.reshape(sample, (nvars, 1))
            y = transform.map_to_canonical(x)
            return bkd.flatten(y)[:, None]

        def jacobian(sample: Array) -> Array:
            # Return full Jacobian (nqoi, nvars) = (nvars, nvars)
            x = bkd.reshape(sample, (nvars, 1))
            _, jac_diag = transform.map_to_canonical_with_jacobian(x)
            # jac_diag is (nvars, 1), create diagonal matrix
            return bkd.diag(bkd.flatten(jac_diag))

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=nvars,
            nvars=nvars,
            fun=fun,
            jacobian=jacobian,
            bkd=bkd,
        )

        checker = DerivativeChecker(function_obj)
        sample = bkd.asarray([[0.5], [0.3], [0.0]])
        errors = checker.check_derivatives(sample)
        assert float(checker.error_ratio(errors[0])) <= 5e-6


class TestGaussianTransformProtocol:
    """Test GaussianTransform satisfies TransformWithJacobianProtocol."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self.marginal = ScipyContinuousMarginal(stats.uniform(0, 1), self._bkd)
        self.transform = GaussianTransform(self.marginal, self._bkd)

    def test_has_bkd(self) -> None:
        """Test has bkd method."""
        assert self.transform.bkd() is not None

    def test_has_nvars(self) -> None:
        """Test has nvars method."""
        assert self.transform.nvars() == 1

    def test_has_map_to_canonical(self) -> None:
        """Test has map_to_canonical method."""
        x = self._bkd.asarray([[0.3, 0.5, 0.7]])  # Shape: (1, nsamples)
        y = self.transform.map_to_canonical(x)
        assert y.shape == (1, 3)

    def test_has_map_from_canonical(self) -> None:
        """Test has map_from_canonical method."""
        y = self._bkd.asarray([[-1.0, 0.0, 1.0]])  # Shape: (1, nsamples)
        x = self.transform.map_from_canonical(y)
        assert x.shape == (1, 3)


class TestNatafTransform:
    """Tests for NatafTransform."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self.marginals: list[MarginalProtocol[Array]] = [
            GaussianMarginal(0.0, 1.0, self._bkd),
            GaussianMarginal(0.0, 1.0, self._bkd),
        ]
        self.correlation = self._bkd.asarray([[1.0, 0.5], [0.5, 1.0]])
        self.transform = NatafTransform(self.marginals, self.correlation, self._bkd)

    def test_nvars(self) -> None:
        """Test nvars returns correct dimension."""
        assert self.transform.nvars() == 2

    def test_marginals(self) -> None:
        """Test marginals accessor."""
        marginals = self.transform.marginals()
        assert len(marginals) == 2

    def test_correlation(self) -> None:
        """Test correlation accessor."""
        corr = self.transform.correlation()
        assert self._bkd.allclose(corr, self.correlation, rtol=1e-6)

    def test_map_to_canonical_shape(self) -> None:
        """Test map to canonical returns correct shape."""
        x = self._bkd.asarray([[0.0, 1.0], [0.0, 1.0]])
        z = self.transform.map_to_canonical(x)
        assert z.shape == (2, 2)

    def test_map_from_canonical_shape(self) -> None:
        """Test map from canonical returns correct shape."""
        z = self._bkd.asarray([[0.0, 1.0], [0.0, 1.0]])
        x = self.transform.map_from_canonical(z)
        assert x.shape == (2, 2)

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves samples."""
        x = self._bkd.asarray([[0.0, 0.5, -0.5], [0.0, 1.0, -1.0]])
        z = self.transform.map_to_canonical(x)
        x_recovered = self.transform.map_from_canonical(z)
        assert self._bkd.allclose(x, x_recovered, rtol=1e-5)

    def test_identity_correlation(self) -> None:
        """Test identity correlation gives independent transform."""
        identity = self._bkd.eye(2)
        transform = NatafTransform(self.marginals, identity, self._bkd)

        x = self._bkd.asarray([[0.0, 1.0], [0.0, 1.0]])
        z = transform.map_to_canonical(x)
        assert self._bkd.allclose(x, z, rtol=1e-5)

    def test_jacobian_shape(self) -> None:
        """Test Jacobian has correct shape."""
        x = self._bkd.asarray([[0.0, 1.0], [0.0, 1.0]])
        _, jacobian = self.transform.map_to_canonical_with_jacobian(x)
        assert jacobian.shape == (2, 2, 2)

    def test_invalid_correlation_shape_raises(self) -> None:
        """Test mismatched correlation shape raises error."""
        with pytest.raises(ValueError):
            NatafTransform(
                self.marginals,
                self._bkd.eye(3),
                self._bkd,
            )

    def test_jacobian_derivative_checker(self, bkd: Backend[Array]) -> None:
        """Test Jacobian using DerivativeChecker."""
        transform = NatafTransform(
            [GaussianMarginal(0.0, 1.0, bkd), GaussianMarginal(0.0, 1.0, bkd)],
            bkd.asarray([[1.0, 0.5], [0.5, 1.0]]),
            bkd,
        )
        nvars = transform.nvars()

        def fun(sample: Array) -> Array:
            # sample is (nvars, 1), output is (nvars, 1)
            x = bkd.reshape(sample, (nvars, 1))
            z = transform.map_to_canonical(x)
            return bkd.flatten(z)[:, None]

        def jacobian(sample: Array) -> Array:
            # Return full Jacobian (nqoi, nvars) = (nvars, nvars)
            x = bkd.reshape(sample, (nvars, 1))
            _, jac = transform.map_to_canonical_with_jacobian(x)
            # jac is (nvars, nvars, 1), extract for single sample
            return jac[:, :, 0]

        function_obj = FunctionWithJacobianFromCallable(
            nqoi=nvars,
            nvars=nvars,
            fun=fun,
            jacobian=jacobian,
            bkd=bkd,
        )

        checker = DerivativeChecker(function_obj)
        sample = bkd.asarray([[0.5], [0.3]])
        errors = checker.check_derivatives(sample)
        assert float(checker.error_ratio(errors[0])) <= 5e-6


class TestNatafTransformNonGaussian:
    """Tests for NatafTransform with non-Gaussian marginals."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd: Backend[Array]) -> None:
        np.random.seed(42)
        self._bkd = bkd
        self.marginals: list[MarginalProtocol[Array]] = [
            ScipyContinuousMarginal(stats.uniform(0, 1), self._bkd),
            ScipyContinuousMarginal(stats.beta(2, 5), self._bkd),
        ]
        self.correlation = self._bkd.asarray([[1.0, 0.3], [0.3, 1.0]])
        self.transform = NatafTransform(self.marginals, self.correlation, self._bkd)

    def test_nvars(self) -> None:
        """Test nvars returns correct dimension."""
        assert self.transform.nvars() == 2

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves samples."""
        x = self._bkd.asarray([[0.3, 0.7], [0.2, 0.4]])
        z = self.transform.map_to_canonical(x)
        x_recovered = self.transform.map_from_canonical(z)
        assert self._bkd.allclose(x, x_recovered, rtol=1e-4)

    @slow_test
    def test_canonical_is_approximately_normal(self) -> None:
        """Test canonical samples are approximately standard normal.

        The correct procedure is:
        1. Generate independent standard normal samples Z
        2. Use map_from_canonical(Z) to get correlated samples X
        3. Use map_to_canonical(X) to transform back to Z'
        4. Z' should be approximately standard normal with identity covariance
        """
        np.random.seed(42)
        n = 10000000

        # Generate independent standard normal samples
        z_initial = self._bkd.asarray(np.random.randn(2, n))

        # Transform to correlated physical space samples
        x = self.transform.map_from_canonical(z_initial)

        # Transform back to canonical (should recover standard normals)
        z = self.transform.map_to_canonical(x)
        z_np = self._bkd.to_numpy(z)

        for i in range(2):
            z_i = z_np[i]
            mean_val = float(np.mean(z_i))
            std_val = float(np.std(z_i))
            # Mean should be close to 0
            assert self._bkd.allclose(
                self._bkd.asarray([mean_val]),
                self._bkd.asarray([0.0]),
                atol=3e-3,
            )
            # Std should be close to 1
            assert self._bkd.allclose(
                self._bkd.asarray([std_val]),
                self._bkd.asarray([1.0]),
                atol=3e-3,
            )


class TestRosenblattTransform:
    """Tests for RosenblattTransform."""

    @pytest.fixture(autouse=True)
    def _setup(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        # Use a bivariate Gaussian PDF for testing
        self.nvars = 2
        self.mean = np.array([0.0, 0.0])
        self.cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        self.cov_inv = np.linalg.inv(self.cov)
        self.cov_det = np.linalg.det(self.cov)

        def joint_pdf(samples: Array) -> Array:
            """Bivariate Gaussian PDF."""
            samples_np = self._bkd.to_numpy(samples)
            nsamples = samples_np.shape[1]
            pdf_vals = np.zeros(nsamples)
            for i in range(nsamples):
                x = samples_np[:, i] - self.mean
                exponent = -0.5 * x @ self.cov_inv @ x
                pdf_vals[i] = np.exp(exponent) / (2 * np.pi * np.sqrt(self.cov_det))
            return self._bkd.asarray(pdf_vals)

        self.joint_pdf = joint_pdf
        bounds = self._bkd.asarray([[-5.0, -5.0], [5.0, 5.0]])
        self.transform = RosenblattTransform(
            self.joint_pdf, self.nvars, self._bkd, bounds
        )

    def test_nvars(self) -> None:
        """Test nvars returns correct dimension."""
        assert self.transform.nvars() == 2

    def test_map_to_uniform_shape(self) -> None:
        """Test map to uniform returns correct shape."""
        x = self._bkd.asarray([[0.0, 0.5], [0.0, 0.5]])
        u = self.transform.map_to_uniform(x)
        assert u.shape == (2, 2)

    def test_map_to_canonical_shape(self) -> None:
        """Test map to canonical returns correct shape."""
        x = self._bkd.asarray([[0.0, 0.5], [0.0, 0.5]])
        z = self.transform.map_to_canonical(x)
        assert z.shape == (2, 2)

    def test_map_from_uniform_shape(self) -> None:
        """Test map from uniform returns correct shape."""
        u = self._bkd.asarray([[0.5, 0.3], [0.5, 0.7]])
        x = self.transform.map_from_uniform(u)
        assert x.shape == (2, 2)

    def test_map_from_canonical_shape(self) -> None:
        """Test map from canonical returns correct shape."""
        z = self._bkd.asarray([[0.0, 0.5], [0.0, 0.5]])
        x = self.transform.map_from_canonical(z)
        assert x.shape == (2, 2)

    def test_uniform_bounds(self) -> None:
        """Test uniform samples are in [0, 1]."""
        x = self._bkd.asarray([[0.0], [0.0]])
        u = self.transform.map_to_uniform(x)
        u_np = self._bkd.to_numpy(u)
        assert np.all(u_np >= 0.0)
        assert np.all(u_np <= 1.0)

    @pytest.mark.skip(
        reason="RosenblattTransform numerical integration is incomplete - "
        "see TODO in rosenblatt.py for proper multivariate integration"
    )
    def test_rosenblatt_recovers_nataf_for_gaussian(self) -> None:
        """Test Rosenblatt gives same result as Nataf for Gaussian marginals.

        For a Gaussian joint distribution, both transforms should produce
        the same independent standard normal samples.

        Note: This test is skipped because the current Rosenblatt implementation
        uses placeholder numerical integration that doesn't properly compute
        marginal densities by integrating out other variables.
        """
        # Create Nataf transform with same Gaussian setup
        correlation = self._bkd.asarray([[1.0, 0.5], [0.5, 1.0]])
        nataf = NatafTransform(
            [
                GaussianMarginal(0.0, 1.0, self._bkd),
                GaussianMarginal(0.0, 1.0, self._bkd),
            ],
            correlation,
            self._bkd,
        )

        # Test at the origin (mean of distribution)
        x = self._bkd.asarray([[0.0], [0.0]])

        # Both transforms applied to the same point
        z_rosenblatt = self.transform.map_to_canonical(x)
        z_nataf = nataf.map_to_canonical(x)

        # For the origin of a zero-mean Gaussian, both should give ~0
        # The Rosenblatt is numerical so use relaxed tolerance
        assert self._bkd.allclose(
            z_rosenblatt,
            z_nataf,
            atol=0.1,  # Relaxed due to numerical integration in Rosenblatt
        )
