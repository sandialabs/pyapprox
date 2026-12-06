"""Cubature as a reference rule pushed forward by a transform.

The weights of a pushforward are the reference rule's, unchanged: a
Gauss-Legendre tensor rule on [-1, 1]^2 mapped onto a box integrates
against the uniform probability measure on that box. A transform maps
any points it is given; pairing it with a suitable rule is the caller's.
"""

from typing import Generic, Tuple

import pytest

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.pushforward import (
    CubatureSequence,
    ReferenceSequenceProtocol,
    pushforward,
)
from pyapprox.quadrature.subset_rules import TensorProductRule
from pyapprox.quadrature.weighted_sum import quadrature_sum
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.protocols.sampling import QuadratureSamplerProtocol


def _legendre(bkd: Backend[Array], nvars: int, npoints: int) -> Tuple[Array, Array]:
    """Gauss-Legendre tensor rule on [-1, 1]^nvars, probability weights."""
    points, weights = AffineGaussRule(LegendrePolynomial1D(bkd))(npoints)
    return TensorProductRule([(points, bkd.flatten(weights))] * nvars, bkd)()


class _GridSequence(Generic[Array]):
    """Point i is (-1 + (2i + 1) / 64) in every variable; equal weights."""

    def __init__(self, bkd: Backend[Array], nvars: int) -> None:
        self._bkd = bkd
        self._nvars = nvars
        self._next = 0

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._nvars

    def sample(self, nsamples: int) -> Tuple[Array, Array]:
        row = self._bkd.asarray(
            [
                -1.0 + (2.0 * ii + 1.0) / 64.0
                for ii in range(self._next, self._next + nsamples)
            ]
        )
        self._next += nsamples
        samples = self._bkd.stack([row] * self._nvars, axis=0)
        return samples, self._bkd.full((nsamples,), 1.0 / nsamples)

    def reset(self) -> None:
        self._next = 0


def _grid(bkd: Backend[Array], nvars: int) -> _GridSequence[Array]:
    return _GridSequence(bkd, nvars)


def _box(bkd: Backend[Array]) -> BoxTransform[Array]:
    return BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)


class TestPushforward:
    def test_integrates_uniform_expectation_on_box(self, bkd: Backend[Array]) -> None:
        samples, weights = pushforward(*_legendre(bkd, 2, 3), _box(bkd))
        x, y = samples[0:1], samples[1:2]
        values = bkd.concatenate([x * y**2, bkd.ones(x.shape)], axis=0)
        # E[x] E[y^2] = 1 * (4^3 - 1) / (3 * 3) = 7 under U[0,2] x U[1,4]
        bkd.assert_allclose(
            quadrature_sum(values, weights, bkd),
            bkd.asarray([[7.0], [1.0]]),
            rtol=1e-14,
        )

    def test_weights_are_the_reference_rules(self, bkd: Backend[Array]) -> None:
        reference_samples, reference_weights = _legendre(bkd, 2, 3)
        samples, weights = pushforward(reference_samples, reference_weights, _box(bkd))
        bkd.assert_allclose(weights, reference_weights, rtol=0.0)
        assert samples.shape == reference_samples.shape == (2, 9)
        assert weights.shape == (9,)

    def test_maps_points_onto_box(self, bkd: Backend[Array]) -> None:
        samples, _ = pushforward(*_legendre(bkd, 2, 2), _box(bkd))
        # 2-point Gauss nodes +-1/sqrt(3) mapped onto [0, 2] and [1, 4]
        root = 1.0 / 3.0**0.5
        bkd.assert_allclose(
            bkd.sort(samples[0]), bkd.asarray([1 - root, 1 - root, 1 + root, 1 + root])
        )
        bkd.assert_allclose(
            bkd.sort(samples[1]),
            bkd.asarray([2.5 - 1.5 * root] * 2 + [2.5 + 1.5 * root] * 2),
        )

    def test_maps_points_from_any_reference(self, bkd: Backend[Array]) -> None:
        # The box map u + 1, 2.5 + 1.5 u applies to any points, here the
        # unit-cube midpoint 0.5.
        samples, weights = pushforward(bkd.full((2, 1), 0.5), bkd.ones((1,)), _box(bkd))
        bkd.assert_allclose(samples, bkd.asarray([[1.5], [3.25]]), rtol=1e-15)
        bkd.assert_allclose(weights, bkd.ones((1,)), rtol=0.0)

    def test_rejects_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"points must have shape \(2, n\)"):
            pushforward(*_legendre(bkd, 3, 2), _box(bkd))

    def test_rejects_weights_shape(self, bkd: Backend[Array]) -> None:
        points, weights = _legendre(bkd, 2, 2)
        with pytest.raises(ValueError, match=r"weights must have shape \(4,\)"):
            pushforward(points, weights[:, None], _box(bkd))

    def test_rejects_non_transform(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="CubatureTransformProtocol"):
            pushforward(*_legendre(bkd, 2, 2), object())  # type: ignore[arg-type]


class TestCubatureSequence:
    def test_maps_points_and_keeps_weights(self, bkd: Backend[Array]) -> None:
        reference_samples, reference_weights = _grid(bkd, 2).sample(4)
        samples, weights = CubatureSequence(_grid(bkd, 2), _box(bkd)).sample(4)
        # [-1, 1] -> [0, 2] is u + 1; [-1, 1] -> [1, 4] is 2.5 + 1.5 u
        bkd.assert_allclose(samples[0], reference_samples[0] + 1.0, rtol=1e-15)
        bkd.assert_allclose(samples[1], 2.5 + 1.5 * reference_samples[1], rtol=1e-15)
        bkd.assert_allclose(weights, reference_weights, rtol=0.0)

    def test_successive_calls_continue_and_reset_restarts(
        self, bkd: Backend[Array]
    ) -> None:
        sequence = CubatureSequence(_grid(bkd, 2), _box(bkd))
        first, _ = sequence.sample(3)
        second, _ = sequence.sample(2)
        whole, _ = CubatureSequence(_grid(bkd, 2), _box(bkd)).sample(5)
        bkd.assert_allclose(bkd.concatenate([first, second], axis=1), whole, rtol=0.0)
        sequence.reset()
        again, _ = sequence.sample(3)
        bkd.assert_allclose(again, first, rtol=0.0)

    def test_nvars_is_the_sequences(self, bkd: Backend[Array]) -> None:
        assert CubatureSequence(_grid(bkd, 2), _box(bkd)).nvars() == 2

    def test_satisfies_sampler_protocols(self, bkd: Backend[Array]) -> None:
        assert isinstance(_grid(bkd, 2), ReferenceSequenceProtocol)
        sequence = CubatureSequence(_grid(bkd, 2), _box(bkd))
        assert isinstance(sequence, QuadratureSamplerProtocol)

    def test_rejects_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="3 variables"):
            CubatureSequence(_grid(bkd, 3), _box(bkd))

    def test_rejects_non_sequence(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="ReferenceSequenceProtocol"):
            CubatureSequence(object(), _box(bkd))  # type: ignore[arg-type]

    def test_rejects_non_transform(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="CubatureTransformProtocol"):
            CubatureSequence(_grid(bkd, 2), object())  # type: ignore[arg-type]


class TestBoxTransform:
    def test_rejects_bad_shape(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"\(nvars, 2\)"):
            BoxTransform(bkd.asarray([0.0, 1.0]), bkd)

    def test_rejects_empty_interval(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="below"):
            BoxTransform(bkd.asarray([[0.0, 1.0], [2.0, 2.0]]), bkd)

    def test_rejects_wrong_nvars_samples(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"\(2, n\)"):
            _box(bkd).map_from_canonical(bkd.zeros((3, 4)))
