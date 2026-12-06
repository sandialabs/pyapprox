"""Tensor products of 1-D (points, weights) rules.

Points and weights match a tensor product built point by point from the
same 1-D rules, the last variable varying fastest, whatever interval each
factor lies on. Pushed forward onto a box the rule integrates against the
uniform measure there.
"""

import itertools
from typing import List, Sequence, Tuple

import pytest

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.pushforward import pushforward
from pyapprox.quadrature.subset_rules import TensorProductRule
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend


def _legendre(bkd: Backend[Array], npoints: int) -> Tuple[Array, Array]:
    """Gauss-Legendre on [-1, 1], probability weights (n,)."""
    points, weights = AffineGaussRule(LegendrePolynomial1D(bkd))(npoints)
    return points, bkd.flatten(weights)


def _unit(bkd: Backend[Array], npoints: int) -> Tuple[Array, Array]:
    """Gauss-Legendre on [0, 1], probability weights (n,)."""
    points, weights = _legendre(bkd, npoints)
    return (points + 1.0) / 2.0, weights


def _pointwise_tensor(
    bkd: Backend[Array], rules_1d: Sequence[Tuple[Array, Array]]
) -> Tuple[Array, Array]:
    """Tensor points and weights, one index tuple at a time, last fastest."""
    points = [bkd.flatten(p) for p, _ in rules_1d]
    weights = [w for _, w in rules_1d]
    columns: List[Array] = []
    products: List[Array] = []
    for idx in itertools.product(*[range(p.shape[0]) for p in points]):
        columns.append(bkd.stack([points[dd][ii] for dd, ii in enumerate(idx)]))
        product = weights[0][idx[0]]
        for dd in range(1, len(idx)):
            product = product * weights[dd][idx[dd]]
        products.append(product)
    return bkd.stack(columns, axis=1), bkd.stack(products)


class TestTensorProductRule:
    def test_matches_pointwise_tensor(self, bkd: Backend[Array]) -> None:
        factors = [_legendre(bkd, 2), _unit(bkd, 3), _legendre(bkd, 4)]
        expected_samples, expected_weights = _pointwise_tensor(bkd, factors)
        samples, weights = TensorProductRule(factors, bkd)()
        bkd.assert_allclose(samples, expected_samples, rtol=0.0, atol=0.0)
        bkd.assert_allclose(weights, expected_weights, rtol=1e-15)

    def test_shapes_and_weight_sum(self, bkd: Backend[Array]) -> None:
        rule = TensorProductRule([_legendre(bkd, 2), _legendre(bkd, 3)], bkd)
        samples, weights = rule()
        assert rule.nvars() == 2
        assert rule.nsamples() == 6
        assert samples.shape == (2, 6)
        assert weights.shape == (6,)
        bkd.assert_allclose(
            bkd.reshape(bkd.sum(weights), (1,)), bkd.asarray([1.0]), rtol=1e-14
        )

    def test_integrates_uniform_expectation(self, bkd: Backend[Array]) -> None:
        # 2-point Gauss is exact to degree 3, 3-point to degree 5.
        rule = TensorProductRule(
            [_legendre(bkd, 2), _legendre(bkd, 3), _legendre(bkd, 2)], bkd
        )
        # E[x^2] E[y^4] E[z^2] = (1/3)(1/5)(1/3) under U[-1, 1]^3
        bkd.assert_allclose(
            rule.integrate(lambda s: s[0:1] ** 2 * s[1:2] ** 4 * s[2:3] ** 2),
            bkd.asarray([[1.0 / 45.0]]),
            rtol=1e-14,
        )

    def test_integrates_mixed_intervals(self, bkd: Backend[Array]) -> None:
        rule = TensorProductRule([_legendre(bkd, 2), _unit(bkd, 3)], bkd)
        # E[x^2] E[y^3] = (1/3)(1/4) under U[-1, 1] x U[0, 1]
        bkd.assert_allclose(
            rule.integrate(lambda s: s[0:1] ** 2 * s[1:2] ** 3),
            bkd.asarray([[1.0 / 12.0]]),
            rtol=1e-14,
        )

    def test_pushed_onto_box(self, bkd: Backend[Array]) -> None:
        points, weights = TensorProductRule([_legendre(bkd, 3)] * 2, bkd)()
        box = BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)
        samples, weights = pushforward(points, weights, box)
        # E[x y^2] = E[x] E[y^2] = 1 * 7 under U[0, 2] x U[1, 4]
        bkd.assert_allclose(
            quadrature_sum(samples[0:1] * samples[1:2] ** 2, weights, bkd),
            bkd.asarray([[7.0]]),
            rtol=1e-14,
        )

    def test_rejects_empty(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="at least one"):
            TensorProductRule([], bkd)

    def test_rejects_multivariate_factor(self, bkd: Backend[Array]) -> None:
        block = TensorProductRule([_legendre(bkd, 2)] * 2, bkd)()
        with pytest.raises(ValueError, match=r"factor 1 points must be \(1, n\)"):
            TensorProductRule([_legendre(bkd, 2), block], bkd)

    def test_rejects_column_weights(self, bkd: Backend[Array]) -> None:
        points, weights = _legendre(bkd, 2)
        with pytest.raises(ValueError, match=r"factor 0 weights must be \(2,\)"):
            TensorProductRule([(points, weights[:, None])], bkd)
