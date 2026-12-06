"""Reweighting a pushed-forward rule to integrate against a target.

w(u) = q(T(u)) |det DT(u)| / rho(u). For an affine map of a uniform
reference w is the box volume, so the Lebesgue integral is the uniform
mean times the volume. For an inverse-CDF map of the uniform measure on
[0, 1] with the matching density as target, w is identically 1.
"""

import math
from typing import Generic, Tuple

import pytest

from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.polynomials.univariate.transformed import TransformedBasis1D
from pyapprox.polynomials.univariate.transforms import BoundedAffineTransform1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.change_of_measure import Lebesgue, change_of_measure
from pyapprox.quadrature.cubature import StroudCdD5
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend


def _unit_legendre(bkd: Backend[Array], npoints: int) -> Tuple[Array, Array]:
    """Gauss-Legendre on [0, 1], probability weights."""
    basis = TransformedBasis1D(
        LegendrePolynomial1D(bkd), BoundedAffineTransform1D(bkd, 0.0, 1.0)
    )
    basis.set_nterms(npoints)
    points, weights = basis.gauss_quadrature_rule(npoints)
    return points, bkd.flatten(weights)


def _stroud(bkd: Backend[Array], nvars: int) -> Tuple[Array, Array, Array]:
    """Degree-5 Stroud points, weights and the uniform log density 2^-d."""
    points, weights = StroudCdD5(bkd, nvars)()
    log_rho = bkd.full((1, points.shape[1]), -nvars * math.log(2.0))
    return points, weights, log_rho


class _ExponentialInverseCDF(Generic[Array]):
    """x = -log(1 - u) / rate, from the uniform measure on [0, 1]."""

    def __init__(self, rate: float, bkd: Backend[Array]) -> None:
        self._rate = rate
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 1

    def map_from_canonical(self, samples: Array) -> Array:
        return -self._bkd.log(1.0 - samples) / self._rate

    def log_abs_det_jacobian(self, samples: Array) -> Array:
        return -math.log(self._rate) - self._bkd.log(1.0 - samples)


class _Exponential(Generic[Array]):
    def __init__(self, rate: float) -> None:
        self._rate = rate

    def log_density(self, samples: Array) -> Array:
        return math.log(self._rate) - self._rate * samples


def _box(bkd: Backend[Array]) -> BoxTransform[Array]:
    return BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)


def _one_and_xy(bkd: Backend[Array], x: Array) -> Array:
    return bkd.concatenate([bkd.ones(x[0:1].shape), x[0:1] * x[1:2]])


class TestLebesgueOnBox:
    def test_integral_is_mean_times_volume(self, bkd: Backend[Array]) -> None:
        points, weights, log_rho = _stroud(bkd, 2)
        samples, lebesgue_weights = change_of_measure(
            points, weights, log_rho, _box(bkd), Lebesgue(bkd)
        )
        lebesgue = quadrature_sum(_one_and_xy(bkd, samples), lebesgue_weights, bkd)
        uniform = quadrature_sum(_one_and_xy(bkd, samples), weights, bkd)
        # int over [0,2]x[1,4] of 1 = 6 and of x*y = 2 * 7.5 = 15
        bkd.assert_allclose(lebesgue, bkd.asarray([[6.0], [15.0]]), rtol=1e-13)
        bkd.assert_allclose(lebesgue, 6.0 * uniform, rtol=1e-13)

    def test_integral_of_xy_on_origin_box(self, bkd: Backend[Array]) -> None:
        # int over [0,2]x[0,3] of x*y = 2 * 4.5 = 9
        points, weights, log_rho = _stroud(bkd, 2)
        box = BoxTransform(bkd.asarray([[0.0, 2.0], [0.0, 3.0]]), bkd)
        samples, lebesgue_weights = change_of_measure(
            points, weights, log_rho, box, Lebesgue(bkd)
        )
        bkd.assert_allclose(
            quadrature_sum(samples[0:1] * samples[1:2], lebesgue_weights, bkd),
            bkd.asarray([[9.0]]),
            rtol=1e-13,
        )

    def test_points_mapped_weights_sum_to_volume(self, bkd: Backend[Array]) -> None:
        points, weights, log_rho = _stroud(bkd, 2)
        samples, lebesgue_weights = change_of_measure(
            points, weights, log_rho, _box(bkd), Lebesgue(bkd)
        )
        bkd.assert_allclose(samples, _box(bkd).map_from_canonical(points), rtol=0.0)
        bkd.assert_allclose(
            bkd.sum(lebesgue_weights, keepdims=True), bkd.asarray([6.0])
        )
        assert lebesgue_weights.shape == (9,)


class TestInverseCDF:
    def test_weight_is_one_for_matching_target(self, bkd: Backend[Array]) -> None:
        points, weights = _unit_legendre(bkd, 8)
        _, changed = change_of_measure(
            points,
            weights,
            bkd.zeros((1, 8)),
            _ExponentialInverseCDF(2.0, bkd),
            _Exponential(2.0),
        )
        bkd.assert_allclose(changed, weights, rtol=1e-13)

    def test_heavier_target_converges_algebraically(self, bkd: Backend[Array]) -> None:
        # Points from Exp(2) reweighted to Exp(1): w(u) = (1 - u)^(-1/2) / 2,
        # an integrable singularity at u = 1, so Gauss-Legendre error falls
        # only like 1/n. The total mass of Exp(1) is 1.
        errors = []
        for npoints in (10, 40, 160):
            points, weights = _unit_legendre(bkd, npoints)
            _, changed = change_of_measure(
                points,
                weights,
                bkd.zeros((1, npoints)),
                _ExponentialInverseCDF(2.0, bkd),
                _Exponential(1.0),
            )
            errors.append(abs(bkd.to_float(bkd.sum(changed)) - 1.0))
        assert errors[0] > errors[1] > errors[2]
        # quadrupling n cuts the error by about 4, far from spectral
        assert 2.0 < errors[1] / errors[2] < 8.0


class TestRejections:
    def test_transform_without_jacobian(self, bkd: Backend[Array]) -> None:
        class _NoJacobian:
            def bkd(self) -> Backend[Array]:
                return bkd

            def nvars(self) -> int:
                return 2

            def map_from_canonical(self, samples: Array) -> Array:
                return samples

        with pytest.raises(TypeError, match="JacobianTransformProtocol"):
            change_of_measure(
                *_stroud(bkd, 2),
                _NoJacobian(),  # type: ignore[arg-type]
                Lebesgue(bkd),
            )

    def test_target_without_density(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="TargetDensityProtocol"):
            change_of_measure(
                *_stroud(bkd, 2),
                _box(bkd),
                object(),  # type: ignore[arg-type]
            )

    def test_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"points must have shape \(2, n\)"):
            change_of_measure(*_stroud(bkd, 3), _box(bkd), Lebesgue(bkd))

    def test_weights_shape(self, bkd: Backend[Array]) -> None:
        points, weights, log_rho = _stroud(bkd, 2)
        with pytest.raises(ValueError, match="weights must have shape"):
            change_of_measure(
                points, weights[:, None], log_rho, _box(bkd), Lebesgue(bkd)
            )

    def test_reference_log_density_shape(self, bkd: Backend[Array]) -> None:
        points, weights, log_rho = _stroud(bkd, 2)
        with pytest.raises(ValueError, match="reference_log_density must have"):
            change_of_measure(
                points, weights, bkd.flatten(log_rho), _box(bkd), Lebesgue(bkd)
            )
