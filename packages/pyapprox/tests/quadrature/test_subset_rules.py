"""Subset rules for a product measure from 1-D factors that declare theirs.

Each factor is a 1-D rule whose measure() says what it integrates
against: a Cubature of a reference rule (uniform probability on an
interval) or a ChangeOfMeasure with a Lebesgue target (length). A subset
rule tensorizes the chosen factors and reports the product measure.
"""

from typing import Generic

import pytest

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.change_of_measure import (
    ChangeOfMeasure,
    Lebesgue,
    TargetDensityProtocol,
)
from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.pushforward import Cubature, PushforwardMeasure
from pyapprox.quadrature.subset_rules import (
    MeasuredRule1DProtocol,
    ProductMeasure,
    TensorProductSubsetRules,
)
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


def _interval(bkd: Backend[Array], lb: float, ub: float) -> BoxTransform[Array]:
    return BoxTransform(bkd.asarray([[lb, ub]]), bkd)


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
        uniform_x = Cubature(_legendre(bkd, 3), _interval(bkd, 0.0, 2.0))
        length_y = ChangeOfMeasure(
            _legendre(bkd, 3), _interval(bkd, 1.0, 4.0), Lebesgue(bkd)
        )
        uniform_z = Cubature(_legendre(bkd, 3), _interval(bkd, -1.0, 1.0))
        factors: list[
            MeasuredRule1DProtocol[
                Array,
                PushforwardMeasure[Array, UniformSymmetricCube]
                | TargetDensityProtocol[Array],
            ]
        ] = [uniform_x, length_y, uniform_z]
        provider = TensorProductSubsetRules(factors)
        rule = provider([0, 1])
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
                ChangeOfMeasure(
                    _legendre(bkd, 2), _interval(bkd, 0.0, 2.0), Lebesgue(bkd)
                ),
                ChangeOfMeasure(
                    _legendre(bkd, 2), _interval(bkd, 0.0, 3.0), Lebesgue(bkd)
                ),
            ]
        )
        bkd.assert_allclose(
            provider([0, 1]).integrate(lambda s: s[0:1] * s[1:2]),
            bkd.asarray([[9.0]]),
            rtol=1e-13,
        )

    def test_measure_is_product_of_chosen_factors(self, bkd: Backend[Array]) -> None:
        factors = [
            Cubature(_legendre(bkd, 2), _interval(bkd, 0.0, 1.0)),
            Cubature(_legendre(bkd, 2), _interval(bkd, 2.0, 3.0)),
            Cubature(_legendre(bkd, 2), _interval(bkd, 4.0, 5.0)),
        ]
        measure = TensorProductSubsetRules(factors)([2, 0]).measure()
        assert isinstance(measure, ProductMeasure)
        assert len(measure.factors) == 2
        assert all(isinstance(m, PushforwardMeasure) for m in measure.factors)
        assert measure.factors[0] is factors[2].measure()
        assert measure.factors[1] is factors[0].measure()

    def test_subset_order_follows_indices(self, bkd: Backend[Array]) -> None:
        factors = [
            Cubature(_legendre(bkd, 2), _interval(bkd, 0.0, 1.0)),
            Cubature(_legendre(bkd, 3), _interval(bkd, 10.0, 11.0)),
        ]
        samples, weights = TensorProductSubsetRules(factors)([1])()
        assert samples.shape == (1, 3)
        assert bkd.to_bool(bkd.all(samples > 10.0))
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.ones((1,)))

    @pytest.mark.parametrize("indices", [[], [0, 0], [3], [-1]])
    def test_rejects_bad_indices(self, bkd: Backend[Array], indices: list[int]) -> None:
        provider = TensorProductSubsetRules(
            [Cubature(_legendre(bkd, 2), _interval(bkd, 0.0, 1.0))] * 2
        )
        with pytest.raises(ValueError):
            provider(indices)

    def test_rejects_multivariate_factor(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="factor 0 has 2 variables"):
            TensorProductSubsetRules([_TwoVariableRule(bkd)])

    def test_rejects_empty_and_non_rules(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="at least one"):
            TensorProductSubsetRules([])
        with pytest.raises(TypeError, match="MeasuredRule1DProtocol"):
            TensorProductSubsetRules([object()])  # type: ignore[arg-type]


class _TwoVariableRule(Generic[Array]):
    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def measure(self) -> UniformSymmetricCube:
        return UniformSymmetricCube(2)

    def __call__(self) -> tuple[Array, Array]:
        return self._bkd.zeros((2, 1)), self._bkd.ones((1,))
