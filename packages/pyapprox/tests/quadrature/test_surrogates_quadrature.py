"""Tests for quadrature module."""

from pyapprox.util.backends.numpy import NumpyBkd


class TestStroudCubature:
    """Tests for Stroud cubature rules."""

    def test_cd2_nsamples(self):
        """Test CdD2 has correct number of samples."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD2

        for d in [2, 3, 5]:
            rule = StroudCdD2(bkd, nvars=d)
            assert rule.nsamples() == 2 * d

    def test_cd3_nsamples(self):
        """Test CdD3 has correct number of samples."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD3

        for d in [2, 3, 4]:
            rule = StroudCdD3(bkd, nvars=d)
            assert rule.nsamples() == 2**d

    def test_cd5_nsamples(self):
        """Test CdD5 has correct number of samples."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD5

        for d in [2, 3, 4]:
            rule = StroudCdD5(bkd, nvars=d)
            assert rule.nsamples() == 2 * d * d + 1

    def test_cd2_integrate_constant(self):
        """Test CdD2 integrates constant exactly."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD2

        rule = StroudCdD2(bkd, nvars=3)

        def const(samples):
            return bkd.ones((1, samples.shape[1]))

        result = rule.integrate(const)
        expected = 1.0  # Probability weights on [-1, 1]^3
        bkd.assert_allclose(
            bkd.asarray([float(result[0, 0])]),
            bkd.asarray([expected]),
            atol=1e-10,
        )

    def test_cd2_integrate_linear(self):
        """Test CdD2 integrates linear function exactly."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD2

        rule = StroudCdD2(bkd, nvars=3)

        # Mean of x + y + z over [-1, 1]^3 = 0
        def linear(samples):
            return bkd.sum(samples, axis=0)[None, :]

        result = rule.integrate(linear)
        bkd.assert_allclose(
            bkd.asarray([float(result[0, 0])]),
            bkd.asarray([0.0]),
            atol=1e-10,
        )

    def test_cd3_integrate_quadratic(self):
        """Test CdD3 integrates quadratic exactly."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD3

        rule = StroudCdD3(bkd, nvars=2)

        # Mean of x^2 + y^2 over [-1, 1]^2 = 2 * (1/3) = 2/3
        def quadratic(samples):
            return (samples[0, :] ** 2 + samples[1, :] ** 2)[None, :]

        result = rule.integrate(quadratic)
        expected = 2.0 / 3.0
        bkd.assert_allclose(
            bkd.asarray([float(result[0, 0])]),
            bkd.asarray([expected]),
            atol=1e-10,
        )

    def test_cd5_integrate_quartic(self):
        """Test CdD5 integrates quartic exactly."""
        bkd = NumpyBkd()
        from pyapprox.quadrature import StroudCdD5

        rule = StroudCdD5(bkd, nvars=2)

        # Mean of x^4 + y^4 over [-1, 1]^2 = 2 * (1/5) = 2/5
        def quartic(samples):
            return (samples[0, :] ** 4 + samples[1, :] ** 4)[None, :]

        result = rule.integrate(quartic)
        expected = 2.0 / 5.0
        bkd.assert_allclose(
            bkd.asarray([float(result[0, 0])]),
            bkd.asarray([expected]),
            atol=1e-10,
        )


class TestParameterizedQuadrature:
    """Tests for ParameterizedTensorProductQuadratureRule."""

    def test_levels(self):
        """Test that different levels produce different sample counts."""
        bkd = NumpyBkd()
        from pyapprox.multiindex import (
            LinearGrowthRule,
        )
        from pyapprox.polynomials.univariate import (
            LegendrePolynomial1D,
        )
        from pyapprox.quadrature import (
            ParameterizedTensorProductQuadratureRule,
        )

        basis = LegendrePolynomial1D(bkd)
        basis.set_nterms(10)

        def quad_rule(n, b=basis):
            return b.gauss_quadrature_rule(n)

        growth = LinearGrowthRule(scale=1, shift=1)

        rule = ParameterizedTensorProductQuadratureRule(
            bkd,
            [quad_rule, quad_rule],
            growth,
        )

        # Level 0: 1x1 = 1 sample
        samples0, _ = rule(0)
        assert samples0.shape[1] == 1

        # Level 1: 2x2 = 4 samples
        samples1, _ = rule(1)
        assert samples1.shape[1] == 4

        # Level 2: 3x3 = 9 samples
        samples2, _ = rule(2)
        assert samples2.shape[1] == 9

    def test_level_integrates_tensor_polynomial(self):
        """Level 2 (3-point Gauss) is exact for x^2 y^4 under U[-1, 1]^2."""
        bkd = NumpyBkd()
        from pyapprox.multiindex import LinearGrowthRule
        from pyapprox.polynomials.univariate import LegendrePolynomial1D
        from pyapprox.quadrature import ParameterizedTensorProductQuadratureRule

        basis = LegendrePolynomial1D(bkd)
        basis.set_nterms(10)

        def quad_rule(n, b=basis):
            return b.gauss_quadrature_rule(n)

        rule = ParameterizedTensorProductQuadratureRule(
            bkd, [quad_rule, quad_rule], LinearGrowthRule(scale=1, shift=1)
        )

        def func(samples):
            return (samples[0] ** 2 * samples[1] ** 4)[None, :]

        # E[x^2] E[y^4] = (1/3)(1/5)
        bkd.assert_allclose(
            rule.integrate(func, 2), bkd.asarray([[1.0 / 15.0]]), rtol=1e-14
        )
