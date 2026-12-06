"""Tests for AffineGaussRule."""

import math
import pickle

import pytest

from pyapprox.polynomials.univariate.gauss_rule import (
    AffineGaussRule,
    lebesgue_gauss_legendre,
)
from pyapprox.polynomials.univariate.globalpoly import (
    HermitePolynomial1D,
    LegendrePolynomial1D,
)
from pyapprox.polynomials.univariate.transforms import (
    BoundedAffineTransform1D,
    UnboundedAffineTransform1D,
)
from pyapprox.util.backends.protocols import Array, Backend


class TestLebesgueGaussLegendre:
    def test_integrates_polynomials_over_interval(self, bkd: Backend[Array]) -> None:
        # int_1^4 x^5 dx = (4^6 - 1) / 6 = 682.5, exact with 3 points.
        points, weights = lebesgue_gauss_legendre(1.0, 4.0, 3, bkd)
        assert points.shape == (1, 3)
        assert weights.shape == (3,)
        integral = bkd.sum(weights * points[0] ** 5, keepdims=True)
        bkd.assert_allclose(integral, bkd.asarray([682.5]), rtol=1e-13)
        bkd.assert_allclose(
            bkd.sum(weights, keepdims=True), bkd.asarray([3.0]), rtol=1e-14
        )

    def test_points_inside_interval(self, bkd: Backend[Array]) -> None:
        points, _ = lebesgue_gauss_legendre(-2.0, 0.5, 6, bkd)
        assert bkd.to_bool(bkd.all(points > -2.0))
        assert bkd.to_bool(bkd.all(points < 0.5))

    def test_rejects_empty_interval(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="below"):
            lebesgue_gauss_legendre(1.0, 1.0, 3, bkd)

    def test_rejects_nonpositive_npoints(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="positive"):
            lebesgue_gauss_legendre(0.0, 1.0, 0, bkd)


class TestAffineGaussRule:
    def test_legendre_on_interval(self, bkd: Backend[Array]) -> None:
        """3-point Gauss-Legendre on [2, 6]: 4 and 4 +- 2 sqrt(3/5)."""
        rule = AffineGaussRule(
            LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 2.0, 6.0)
        )
        points, weights = rule(3)
        offset = 2.0 * math.sqrt(3.0 / 5.0)
        bkd.assert_allclose(points, bkd.asarray([[4.0 - offset, 4.0, 4.0 + offset]]))
        bkd.assert_allclose(
            weights, bkd.asarray([[5.0 / 18.0], [8.0 / 18.0], [5.0 / 18.0]])
        )

    def test_mapped_hermite_moments(self, bkd: Backend[Array]) -> None:
        """Hermite mapped by loc 1.5, scale 0.5 has mean 1.5, variance 0.25."""
        rule = AffineGaussRule(
            HermitePolynomial1D(bkd, rho=0.0, prob_meas=True),
            UnboundedAffineTransform1D(bkd, loc=1.5, scale=0.5),
        )
        points, weights = rule(5)
        first = bkd.dot(points, weights)[0]
        second = bkd.dot(points**2, weights)[0]
        bkd.assert_allclose(first, bkd.asarray([1.5]), rtol=1e-14)
        bkd.assert_allclose(second - first**2, bkd.asarray([0.25]), rtol=1e-13)

    def test_without_transform_is_canonical(self, bkd: Backend[Array]) -> None:
        poly = LegendrePolynomial1D(bkd)
        poly.set_nterms(4)
        expected = poly.gauss_quadrature_rule(4)
        points, weights = AffineGaussRule(LegendrePolynomial1D(bkd))(4)
        bkd.assert_allclose(points, expected[0])
        bkd.assert_allclose(weights, expected[1])

    def test_grows_with_npoints(self, bkd: Backend[Array]) -> None:
        rule = AffineGaussRule(LegendrePolynomial1D(bkd))
        assert rule(2)[0].shape == (1, 2)
        assert rule(7)[0].shape == (1, 7)
        assert rule(3)[0].shape == (1, 3)

    def test_pickle_round_trip(self, numpy_bkd: Backend[Array]) -> None:
        rule = AffineGaussRule(
            LegendrePolynomial1D(numpy_bkd),
            BoundedAffineTransform1D(numpy_bkd, -1.0, 4.0),
        )
        restored = pickle.loads(pickle.dumps(rule))
        numpy_bkd.assert_allclose(restored(5)[0], rule(5)[0])
        numpy_bkd.assert_allclose(restored(5)[1], rule(5)[1])

    def test_rejects_bad_arguments(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="GaussPolynomialProtocol"):
            AffineGaussRule("not a polynomial")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Univariate1DTransformProtocol"):
            AffineGaussRule(
                LegendrePolynomial1D(numpy_bkd),
                "not a transform",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="positive"):
            AffineGaussRule(LegendrePolynomial1D(numpy_bkd))(0)
