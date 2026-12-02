"""
Tests for the D-optimal criterion.

With phi_k the k-th row of the design factors and sigma_k the noise
multiplier, the information matrices are

    least squares:  M1 = sum_k w_k phi_k phi_k^T,
                    M0 = sum_k w_k sigma_k^2 phi_k phi_k^T
    quantile:       M0 = sum_k w_k phi_k phi_k^T,
                    M1 = sum_k w_k phi_k phi_k^T / sigma_k

and the criterion is f = -log det M1 (homoscedastic, M0 = M1) or
f = log det(M1^{-1} M0 M1^{-1}) (heteroscedastic). The value and gradient
are compared with these closed forms, built here from phi_k and sigma_k
rather than from the producers' per-point matrices, and the gradient is
checked by finite differences and by autodiff.
"""

from typing import Generic, Optional, Tuple

import numpy as np
import pytest

from pyapprox.expdesign.local.criteria.d_optimal import (
    DOptimalCriterion,
    DOptimalQuantileCriterion,
)
from pyapprox.expdesign.local.design_matrices.least_squares import (
    LeastSquaresDesignMatrices,
)
from pyapprox.expdesign.local.design_matrices.quantile import (
    QuantileDesignMatrices,
)
from pyapprox.functions.derivative_checks.derivative_checker import (
    DerivativeChecker,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend

NPTS = 7
NVARS = 4
CASES = pytest.mark.parametrize(
    "regression, heteroscedastic",
    [
        ("least_squares", False),
        ("least_squares", True),
        ("quantile", False),
        ("quantile", True),
    ],
)


class _Data(Generic[Array]):
    """Design factors, noise multipliers and simplex weights."""

    def __init__(self, bkd: Backend[Array], heteroscedastic: bool) -> None:
        rng = np.random.default_rng(42)
        self.bkd = bkd
        self.factors = bkd.asarray(rng.standard_normal((NPTS, NVARS)))
        self.noise_mult: Optional[Array] = (
            bkd.asarray(1.0 + np.abs(rng.standard_normal(NPTS)))
            if heteroscedastic
            else None
        )
        raw = rng.uniform(0.1, 1.0, (NPTS, 1))
        self.weights = bkd.asarray(raw / raw.sum())

    def criterion(self, regression: str) -> DOptimalCriterion[Array]:
        if regression == "least_squares":
            return DOptimalCriterion(
                LeastSquaresDesignMatrices(self.factors, self.bkd, self.noise_mult),
                self.bkd,
            )
        return DOptimalQuantileCriterion(
            QuantileDesignMatrices(self.factors, self.bkd, self.noise_mult),
            self.bkd,
        )

    def point_scales(self, regression: str) -> Tuple[Array, Array]:
        """Per-point scales (c0_k, c1_k) with M_i = sum_k w_k c_i_k phi_k phi_k^T."""
        ones = self.bkd.ones((NPTS,))
        if self.noise_mult is None:
            return ones, ones
        if regression == "least_squares":
            return self.noise_mult**2, ones
        return ones, 1.0 / self.noise_mult

    def matrix(self, scale: Array) -> Array:
        """sum_k w_k scale_k phi_k phi_k^T."""
        weighted = (self.weights[:, 0] * scale)[:, None] * self.factors
        return self.factors.T @ weighted

    def quadratic_forms(self, matrix: Array) -> Array:
        """phi_k^T matrix^{-1} phi_k for every k. Shape: (NPTS,)"""
        return self.bkd.sum(
            self.factors * (self.factors @ self.bkd.inv(matrix)), axis=1
        )


class TestDOptimalCriterion:
    @CASES
    def test_value_matches_closed_form(
        self, bkd: Backend[Array], regression: str, heteroscedastic: bool
    ) -> None:
        data = _Data(bkd, heteroscedastic)
        crit = data.criterion(regression)
        c0, c1 = data.point_scales(regression)
        M1 = data.matrix(c1)
        if heteroscedastic:
            M1_inv = bkd.inv(M1)
            _, expected = bkd.slogdet(M1_inv @ data.matrix(c0) @ M1_inv)
        else:
            _, logdet_M1 = bkd.slogdet(M1)
            expected = -logdet_M1
        value = crit(data.weights)
        assert value.shape == (1, 1)
        bkd.assert_allclose(value, bkd.reshape(expected, (1, 1)), rtol=1e-12)

    @CASES
    def test_jacobian_matches_closed_form(
        self, bkd: Backend[Array], regression: str, heteroscedastic: bool
    ) -> None:
        data = _Data(bkd, heteroscedastic)
        crit = data.criterion(regression)
        c0, c1 = data.point_scales(regression)
        M1 = data.matrix(c1)
        # trace(M^{-1} c_k phi_k phi_k^T) = c_k phi_k^T M^{-1} phi_k
        expected = -c1 * data.quadratic_forms(M1)
        if heteroscedastic:
            expected = 2 * expected + c0 * data.quadratic_forms(data.matrix(c0))
        jac = crit.jacobian(data.weights)
        assert jac.shape == (1, NPTS)
        bkd.assert_allclose(jac, bkd.reshape(expected, (1, NPTS)), rtol=1e-12)

    @CASES
    def test_jacobian_by_finite_differences(
        self, bkd: Backend[Array], regression: str, heteroscedastic: bool
    ) -> None:
        data = _Data(bkd, heteroscedastic)
        checker = DerivativeChecker(data.criterion(regression))
        errors = checker.check_derivatives(data.weights, relative=True, central=True)
        assert bkd.to_float(checker.error_ratio(errors[0])) <= 1e-6

    @CASES
    def test_jacobian_by_autodiff(
        self,
        torch_bkd: AutodiffBackend[Array],
        regression: str,
        heteroscedastic: bool,
    ) -> None:
        bkd = torch_bkd
        data = _Data(bkd, heteroscedastic)
        crit = data.criterion(regression)

        def value(flat: Array) -> Array:
            return crit(bkd.reshape(flat, (NPTS, 1)))[:, 0]

        bkd.assert_allclose(
            bkd.jacobian(value, data.weights[:, 0]),
            crit.jacobian(data.weights),
            rtol=1e-10,
        )

    def test_dimensions(self, bkd: Backend[Array]) -> None:
        crit = _Data(bkd, False).criterion("least_squares")
        assert crit.nvars() == NPTS
        assert crit.nqoi() == 1
        assert crit.ndesign_vars() == NVARS
