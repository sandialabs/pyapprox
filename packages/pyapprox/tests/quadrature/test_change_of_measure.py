"""Reweighting a pushed-forward rule to integrate against a target.

w(u) = q(T(u)) |det DT(u)| / rho(u). For an affine map of a uniform
reference w is the box volume, so the Lebesgue integral is the uniform
mean times the volume. For an inverse-CDF map of the uniform measure on
[0, 1] with the matching density as target, w is identically 1.
"""

import math
from typing import Generic, Tuple

import pytest

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.change_of_measure import ChangeOfMeasure, Lebesgue
from pyapprox.quadrature.cubature import StroudCdD5
from pyapprox.quadrature.measures import (
    ReferenceMeasure,
    UniformSymmetricCube,
    UniformUnitCube,
)
from pyapprox.quadrature.pushforward import Cubature
from pyapprox.util.backends.protocols import Array, Backend


class _UnitLegendreRule(Generic[Array]):
    """Gauss-Legendre on [0, 1], probability weights."""

    def __init__(self, bkd: Backend[Array], npoints: int) -> None:
        self._bkd = bkd
        self._rule = AffineGaussRule(
            LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
        )
        self._npoints = npoints

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def reference_measure(self) -> UniformUnitCube:
        return UniformUnitCube(1)

    def nvars(self) -> int:
        return 1

    def nsamples(self) -> int:
        return self._npoints

    def __call__(self) -> Tuple[Array, Array]:
        points, weights = self._rule(self._npoints)
        return points, self._bkd.flatten(weights)


class _ExponentialInverseCDF(Generic[Array]):
    """x = -log(1 - u) / rate, from the uniform measure on [0, 1]."""

    def __init__(self, rate: float, bkd: Backend[Array]) -> None:
        self._rate = rate
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 1

    def check_reference(self, reference: UniformUnitCube) -> None:
        if not isinstance(reference, UniformUnitCube):
            raise TypeError(f"expected UniformUnitCube, got {reference!r}")

    def map_from_reference(self, samples: Array) -> Array:
        return -self._bkd.log(1.0 - samples) / self._rate

    def log_abs_det_jacobian(self, samples: Array) -> Array:
        return -math.log(self._rate) - self._bkd.log(1.0 - samples)


class _Exponential(Generic[Array]):
    def __init__(self, rate: float) -> None:
        self._rate = rate

    def log_density(self, samples: Array) -> Array:
        return math.log(self._rate) - self._rate * samples


class _NoDensity(ReferenceMeasure):
    """A reference measure without a Lebesgue density."""


class _NoDensityRule(Generic[Array]):
    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def reference_measure(self) -> _NoDensity:
        return _NoDensity(2)

    def nvars(self) -> int:
        return 2

    def nsamples(self) -> int:
        return 1

    def __call__(self) -> Tuple[Array, Array]:
        return self._bkd.zeros((2, 1)), self._bkd.ones((1,))


def _box(bkd: Backend[Array]) -> BoxTransform[Array]:
    return BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)


class TestLebesgueOnBox:
    def test_integral_is_mean_times_volume(self, bkd: Backend[Array]) -> None:
        rule = StroudCdD5(bkd, 2)
        lebesgue = ChangeOfMeasure(rule, _box(bkd), Lebesgue(bkd))
        uniform = Cubature(rule, _box(bkd))

        def fun(x: Array) -> Array:
            return bkd.concatenate([bkd.ones(x[0:1].shape), x[0:1] * x[1:2]])

        # int over [0,2]x[1,4] of 1 = 6 and of x*y = 2 * 7.5 = 15
        bkd.assert_allclose(
            lebesgue.integrate(fun), bkd.asarray([[6.0], [15.0]]), rtol=1e-13
        )
        bkd.assert_allclose(
            lebesgue.integrate(fun), 6.0 * uniform.integrate(fun), rtol=1e-13
        )

    def test_points_unchanged_weights_sum_to_volume(self, bkd: Backend[Array]) -> None:
        rule = StroudCdD5(bkd, 2)
        samples, weights = ChangeOfMeasure(rule, _box(bkd), Lebesgue(bkd))()
        expected_samples, _ = Cubature(rule, _box(bkd))()
        bkd.assert_allclose(samples, expected_samples, rtol=0.0)
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.asarray([6.0]))

    def test_measure_is_target(self, bkd: Backend[Array]) -> None:
        target = Lebesgue(bkd)
        rule = ChangeOfMeasure(StroudCdD5(bkd, 2), _box(bkd), target)
        assert rule.measure() is target
        assert rule.nvars() == 2
        assert rule.nsamples() == 9


class TestInverseCDF:
    def test_weight_is_one_for_matching_target(self, bkd: Backend[Array]) -> None:
        rule = _UnitLegendreRule(bkd, 8)
        _, reference_weights = rule()
        changed = ChangeOfMeasure(
            rule, _ExponentialInverseCDF(2.0, bkd), _Exponential(2.0)
        )
        _, weights = changed()
        bkd.assert_allclose(weights, reference_weights, rtol=1e-13)

    def test_heavier_target_converges_algebraically(self, bkd: Backend[Array]) -> None:
        # Points from Exp(2) reweighted to Exp(1): w(u) = (1 - u)^(-1/2) / 2,
        # an integrable singularity at u = 1, so Gauss-Legendre error falls
        # only like 1/n. The total mass of Exp(1) is 1.
        errors = []
        for npoints in (10, 40, 160):
            changed = ChangeOfMeasure(
                _UnitLegendreRule(bkd, npoints),
                _ExponentialInverseCDF(2.0, bkd),
                _Exponential(1.0),
            )
            mass = changed.integrate(lambda x: bkd.ones(x.shape))
            errors.append(abs(bkd.to_float(mass[0, 0]) - 1.0))
        assert errors[0] > errors[1] > errors[2]
        # quadrupling n cuts the error by about 4, far from spectral
        assert 2.0 < errors[1] / errors[2] < 8.0


class TestRejections:
    def test_reference_without_density(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="Lebesgue density"):
            # The ignore is the static half: mypy --strict reports an
            # unused ignore if a density-free reference ever type-checks.
            ChangeOfMeasure(  # type: ignore[misc]
                _NoDensityRule(bkd),
                _box(bkd),
                Lebesgue(bkd),
            )

    def test_transform_without_jacobian(self, bkd: Backend[Array]) -> None:
        class _NoJacobian:
            def bkd(self) -> Backend[Array]:
                return bkd

            def nvars(self) -> int:
                return 2

            def check_reference(self, reference: UniformSymmetricCube) -> None:
                return None

            def map_from_reference(self, samples: Array) -> Array:
                return samples

        with pytest.raises(TypeError, match="JacobianTransformProtocol"):
            ChangeOfMeasure(
                StroudCdD5(bkd, 2),
                _NoJacobian(),  # type: ignore[arg-type]
                Lebesgue(bkd),
            )

    def test_target_without_density(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="TargetDensityProtocol"):
            ChangeOfMeasure(
                StroudCdD5(bkd, 2),
                _box(bkd),
                object(),  # type: ignore[arg-type]
            )

    def test_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="3 variables"):
            ChangeOfMeasure(StroudCdD5(bkd, 3), _box(bkd), Lebesgue(bkd))
