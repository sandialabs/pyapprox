"""Subset rules for a product measure from 1-D factors.

Each factor is a 1-D rule, points (1, n) and weights (n,); what it
integrates against is fixed by how it was built: probability weights on
an interval (uniform), or Lebesgue weights (length). A subset rule
tensorizes the chosen factors.
"""

from typing import Tuple

import pytest

from pyapprox.polynomials.univariate.gauss_rule import (
    AffineGaussRule,
    lebesgue_gauss_legendre,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.subset_rules import TensorProductSubsetRules
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.util.backends.protocols import Array, Backend


def _legendre(
    bkd: Backend[Array], npoints: int
) -> ReferenceRule1D[Array, UniformSymmetricCube]:
    return ReferenceRule1D(
        AffineGaussRule(LegendrePolynomial1D(bkd)),
        npoints,
        UniformSymmetricCube(1),
        bkd,
    )


def _uniform(
    bkd: Backend[Array], lb: float, ub: float, npoints: int
) -> Tuple[Array, Array]:
    """Gauss-Legendre on [lb, ub] with probability weights."""
    points, weights = lebesgue_gauss_legendre(lb, ub, npoints, bkd)
    return points, weights / (ub - lb)


class TestReferenceRule1D:
    def test_declares_measure_and_probability_weights(
        self, bkd: Backend[Array]
    ) -> None:
        rule = _legendre(bkd, 4)
        points, weights = rule()
        assert points.shape == (1, 4)
        assert weights.shape == (4,)
        assert rule.reference_measure() == UniformSymmetricCube(1)
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.ones((1,)))

    def test_rejects_multivariate_measure(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="one variable"):
            ReferenceRule1D(
                AffineGaussRule(LegendrePolynomial1D(bkd)),
                3,
                UniformSymmetricCube(2),
                bkd,
            )

    def test_rejects_nonpositive_npoints(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="positive"):
            ReferenceRule1D(
                AffineGaussRule(LegendrePolynomial1D(bkd)),
                0,
                UniformSymmetricCube(1),
                bkd,
            )


class TestTensorProductSubsetRules:
    def test_mixed_probability_and_lebesgue_factors(self, bkd: Backend[Array]) -> None:
        factors = [
            _uniform(bkd, 0.0, 2.0, 3),
            lebesgue_gauss_legendre(1.0, 4.0, 3, bkd),
            _uniform(bkd, -1.0, 1.0, 3),
        ]
        rule = TensorProductSubsetRules(factors, bkd)([0, 1])
        # E_{U[0,2]}[x] * int_1^4 y dy = 1 * 7.5
        bkd.assert_allclose(
            rule.integrate(lambda s: s[0:1] * s[1:2]),
            bkd.asarray([[7.5]]),
            rtol=1e-13,
        )
        assert rule.nvars() == 2
        assert rule.nsamples() == 9

    def test_both_lebesgue_matches_box_integral(self, bkd: Backend[Array]) -> None:
        # int over [0,2]x[0,3] of x*y = 2 * 4.5 = 9
        provider = TensorProductSubsetRules(
            [
                lebesgue_gauss_legendre(0.0, 2.0, 2, bkd),
                lebesgue_gauss_legendre(0.0, 3.0, 2, bkd),
            ],
            bkd,
        )
        bkd.assert_allclose(
            provider([0, 1]).integrate(lambda s: s[0:1] * s[1:2]),
            bkd.asarray([[9.0]]),
            rtol=1e-13,
        )

    def test_subset_order_follows_indices(self, bkd: Backend[Array]) -> None:
        factors = [_uniform(bkd, 0.0, 1.0, 2), _uniform(bkd, 10.0, 11.0, 3)]
        provider = TensorProductSubsetRules(factors, bkd)
        samples, weights = provider([1])()
        assert samples.shape == (1, 3)
        assert bkd.to_bool(bkd.all(samples > 10.0))
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.ones((1,)))
        # Rows follow the indices given: x1 first, then x0.
        samples, _ = provider([1, 0])()
        assert bkd.to_bool(bkd.all(samples[0] > 10.0))
        assert bkd.to_bool(bkd.all(samples[1] < 1.0))

    @pytest.mark.parametrize("indices", [[], [0, 0], [3], [-1]])
    def test_rejects_bad_indices(self, bkd: Backend[Array], indices: list[int]) -> None:
        provider = TensorProductSubsetRules([_uniform(bkd, 0.0, 1.0, 2)] * 2, bkd)
        with pytest.raises(ValueError):
            provider(indices)

    def test_rejects_multivariate_factor(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"factor 0 points must be \(1, n\)"):
            TensorProductSubsetRules([(bkd.zeros((2, 1)), bkd.ones((1,)))], bkd)

    def test_rejects_mismatched_weights(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"factor 0 weights must be \(3,\)"):
            TensorProductSubsetRules([(bkd.zeros((1, 3)), bkd.ones((3, 1)))], bkd)

    def test_rejects_empty(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="at least one"):
            TensorProductSubsetRules([], bkd)
