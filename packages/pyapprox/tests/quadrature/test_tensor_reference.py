"""Tensor products of 1-D reference rules.

A tensor of Gauss-Legendre factors on ``UniformSymmetricCube(1)``
declares ``UniformSymmetricCube(d)`` and pairs with ``BoxTransform``
under mypy; factors on different measures declare a ``ProductReference``,
which ``BoxTransform`` rejects statically and at runtime. Points and
weights match a tensor product built point by point from the same 1-D
rules, the last variable varying fastest.
"""

import itertools
from typing import Generic, List, Sequence, Tuple

import pytest

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.measures import (
    ProductReference,
    ReferenceMeasure,
    UniformSymmetricCube,
    UniformUnitCube,
)
from pyapprox.quadrature.pushforward import Cubature, ReferenceRuleProtocol
from pyapprox.quadrature.tensor_reference import (
    CommonMeasureTensorRule,
    MixedMeasureTensorRule,
)
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.util.backends.protocols import Array, Backend


class _UnitIntervalGauss(Generic[Array]):
    """Gauss-Legendre points mapped onto [0, 1], probability weights."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._rule = AffineGaussRule(LegendrePolynomial1D(bkd))

    def __call__(self, npoints: int) -> Tuple[Array, Array]:
        points, weights = self._rule(npoints)
        return (points + 1.0) / 2.0, weights


def _legendre(
    bkd: Backend[Array], npoints: int
) -> ReferenceRule1D[Array, UniformSymmetricCube]:
    return ReferenceRule1D(
        AffineGaussRule(LegendrePolynomial1D(bkd)),
        npoints,
        UniformSymmetricCube(1),
        bkd,
    )


def _unit(bkd: Backend[Array], npoints: int) -> ReferenceRule1D[Array, UniformUnitCube]:
    return ReferenceRule1D(_UnitIntervalGauss(bkd), npoints, UniformUnitCube(1), bkd)


def _pointwise_tensor(
    bkd: Backend[Array], rules_1d: Sequence[Tuple[Array, Array]]
) -> Tuple[Array, Array]:
    """Tensor points and weights, one index tuple at a time, last fastest."""
    points = [bkd.flatten(p) for p, _ in rules_1d]
    weights = [bkd.flatten(w) for _, w in rules_1d]
    columns: List[Array] = []
    products: List[Array] = []
    for idx in itertools.product(*[range(p.shape[0]) for p in points]):
        columns.append(bkd.stack([points[dd][ii] for dd, ii in enumerate(idx)]))
        product = weights[0][idx[0]]
        for dd in range(1, len(idx)):
            product = product * weights[dd][idx[dd]]
        products.append(product)
    return bkd.stack(columns, axis=1), bkd.stack(products)


class TestCommonMeasureTensorRule:
    def test_matches_pointwise_tensor(self, bkd: Backend[Array]) -> None:
        npoints_1d = [2, 3, 4]
        rule = CommonMeasureTensorRule([_legendre(bkd, n) for n in npoints_1d])
        gauss = AffineGaussRule(LegendrePolynomial1D(bkd))
        expected_samples, expected_weights = _pointwise_tensor(
            bkd, [gauss(n) for n in npoints_1d]
        )
        samples, weights = rule()
        bkd.assert_allclose(samples, expected_samples, rtol=0.0, atol=0.0)
        bkd.assert_allclose(weights, expected_weights, rtol=1e-15)

    def test_declares_d_variate_measure(self, bkd: Backend[Array]) -> None:
        rule = CommonMeasureTensorRule([_legendre(bkd, n) for n in [2, 3, 4]])
        assert rule.reference_measure() == UniformSymmetricCube(3)
        assert rule.nvars() == 3
        assert rule.nsamples() == 24

    def test_shapes_and_weight_sum(self, bkd: Backend[Array]) -> None:
        samples, weights = CommonMeasureTensorRule(
            [_legendre(bkd, n) for n in [2, 3]]
        )()
        assert samples.shape == (2, 6)
        assert weights.shape == (6,)
        bkd.assert_allclose(
            bkd.reshape(bkd.sum(weights), (1,)), bkd.asarray([1.0]), rtol=1e-14
        )

    def test_integrates_uniform_expectation(self, bkd: Backend[Array]) -> None:
        # 2-point Gauss is exact to degree 3, 3-point to degree 5.
        samples, weights = CommonMeasureTensorRule(
            [_legendre(bkd, n) for n in [2, 3, 2]]
        )()
        values = samples[0] ** 2 * samples[1] ** 4 * samples[2] ** 2
        # E[x^2] E[y^4] E[z^2] = (1/3)(1/5)(1/3) under U[-1, 1]^3
        bkd.assert_allclose(
            bkd.reshape(bkd.sum(values * weights), (1,)),
            bkd.asarray([1.0 / 45.0]),
            rtol=1e-14,
        )

    def test_cubature_on_box(self, bkd: Backend[Array]) -> None:
        rule = CommonMeasureTensorRule([_legendre(bkd, 3) for _ in range(2)])
        box = BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)
        cubature = Cubature(rule, box)

        def fun(samples: Array) -> Array:
            return samples[0:1] * samples[1:2] ** 2

        # E[x] E[y^2] = 1 * 7 under U[0, 2] x U[1, 4]
        bkd.assert_allclose(cubature.integrate(fun), bkd.asarray([[7.0]]), rtol=1e-14)

    def test_box_maps_unit_cube_points(self, bkd: Backend[Array]) -> None:
        # The box map x = u + 1 applies to any points: with u ~ U[0, 1],
        # E[x] = 1.5.
        rule = CommonMeasureTensorRule([_unit(bkd, 2) for _ in range(2)])
        box = BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)
        bkd.assert_allclose(
            Cubature(rule, box).integrate(lambda s: s[0:1]),
            bkd.asarray([[1.5]]),
            rtol=1e-14,
        )

    def test_rejects_different_measures(self, bkd: Backend[Array]) -> None:
        # Both measures are continuous, so mypy accepts the pair and the
        # constructor rejects it.
        with pytest.raises(ValueError, match="MixedMeasureTensorRule"):
            CommonMeasureTensorRule([_legendre(bkd, 2), _unit(bkd, 2)])

    def test_rejects_empty(self, bkd: Backend[Array]) -> None:
        factors: List[ReferenceRuleProtocol[Array, ReferenceMeasure]] = []
        with pytest.raises(ValueError, match="at least one"):
            CommonMeasureTensorRule(factors)

    def test_rejects_multivariate_factor(self, bkd: Backend[Array]) -> None:
        block = CommonMeasureTensorRule([_legendre(bkd, 2) for _ in range(2)])
        factors: List[ReferenceRuleProtocol[Array, UniformSymmetricCube]] = [
            _legendre(bkd, 2),
            block,
        ]
        with pytest.raises(ValueError, match="factor 1 has 2 variables"):
            CommonMeasureTensorRule(factors)

    def test_rejects_non_rule(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="ReferenceRuleProtocol"):
            CommonMeasureTensorRule([_legendre(bkd, 2), object()])  # type: ignore[arg-type]


class TestMixedMeasureTensorRule:
    def test_declares_product_reference(self, bkd: Backend[Array]) -> None:
        rule = MixedMeasureTensorRule([_legendre(bkd, 2), _unit(bkd, 3)])
        assert rule.reference_measure() == ProductReference(
            2, (UniformSymmetricCube(1), UniformUnitCube(1))
        )
        assert rule.nvars() == 2
        assert rule.nsamples() == 6

    def test_matches_pointwise_tensor(self, bkd: Backend[Array]) -> None:
        rule = MixedMeasureTensorRule([_legendre(bkd, 2), _unit(bkd, 3)])
        expected_samples, expected_weights = _pointwise_tensor(
            bkd,
            [AffineGaussRule(LegendrePolynomial1D(bkd))(2), _UnitIntervalGauss(bkd)(3)],
        )
        samples, weights = rule()
        bkd.assert_allclose(samples, expected_samples, rtol=0.0, atol=0.0)
        bkd.assert_allclose(weights, expected_weights, rtol=1e-15)

    def test_integrates_product_expectation(self, bkd: Backend[Array]) -> None:
        samples, weights = MixedMeasureTensorRule([_legendre(bkd, 2), _unit(bkd, 3)])()
        values = samples[0] ** 2 * samples[1] ** 3
        # E[x^2] E[y^3] = (1/3)(1/4) under U[-1, 1] x U[0, 1]
        bkd.assert_allclose(
            bkd.reshape(bkd.sum(values * weights), (1,)),
            bkd.asarray([1.0 / 12.0]),
            rtol=1e-14,
        )

    def test_cubature_on_box(self, bkd: Backend[Array]) -> None:
        rule = MixedMeasureTensorRule([_legendre(bkd, 3), _legendre(bkd, 3)])
        box = BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)
        # E[x] E[y^2] = 1 * 7 under U[0, 2] x U[1, 4]
        bkd.assert_allclose(
            Cubature(rule, box).integrate(lambda s: s[0:1] * s[1:2] ** 2),
            bkd.asarray([[7.0]]),
            rtol=1e-14,
        )

    def test_rejects_empty(self, bkd: Backend[Array]) -> None:
        factors: List[ReferenceRuleProtocol[Array, ReferenceMeasure]] = []
        with pytest.raises(ValueError, match="at least one"):
            MixedMeasureTensorRule(factors)


class TestProductReference:
    def test_rejects_empty_factors(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            ProductReference(1, ())

    def test_rejects_nvars_mismatch(self) -> None:
        with pytest.raises(ValueError, match="factors have 3"):
            ProductReference(2, (UniformSymmetricCube(1), UniformUnitCube(2)))

    def test_counts_multivariate_factors(self) -> None:
        measure = ProductReference(3, (UniformSymmetricCube(1), UniformUnitCube(2)))
        assert measure.nvars == 3
