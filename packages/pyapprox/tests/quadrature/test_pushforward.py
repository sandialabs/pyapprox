"""Cubature as a reference rule pushed forward by a transform.

The weights of a pushforward are the reference rule's, unchanged: a
Gauss-Legendre tensor rule on [-1, 1]^2 mapped onto a box integrates
against the uniform probability measure on that box. A rule whose
reference measure the transform does not accept is rejected by mypy and,
at runtime, by ``check_reference``.
"""

from typing import Generic, Tuple

import pytest

from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.measures import (
    ReferenceMeasure,
    UniformSymmetricCube,
    UniformUnitCube,
)
from pyapprox.quadrature.pushforward import (
    Cubature,
    CubatureSequence,
    M,
    PushforwardMeasure,
    ReferenceSequenceProtocol,
)
from pyapprox.quadrature.tensor_reference import CommonMeasureTensorRule
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.protocols.sampling import QuadratureSamplerProtocol


class _LegendreRule(Generic[Array]):
    """Gauss-Legendre tensor rule on [-1, 1]^nvars, probability weights."""

    def __init__(self, bkd: Backend[Array], nvars: int, npoints: int) -> None:
        self._bkd = bkd
        self._nvars = nvars
        factor = ReferenceRule1D(
            AffineGaussRule(LegendrePolynomial1D(bkd)),
            npoints,
            UniformSymmetricCube(1),
            bkd,
        )
        self._rule = CommonMeasureTensorRule([factor] * nvars)

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def reference_measure(self) -> UniformSymmetricCube:
        return UniformSymmetricCube(self._nvars)

    def nvars(self) -> int:
        return self._nvars

    def nsamples(self) -> int:
        return self._rule.nsamples()

    def __call__(self) -> Tuple[Array, Array]:
        return self._rule()


class _UnitCubeRule(Generic[Array]):
    """Midpoints of [0, 1]^nvars with equal weights."""

    def __init__(self, bkd: Backend[Array], nvars: int) -> None:
        self._bkd = bkd
        self._nvars = nvars

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def reference_measure(self) -> UniformUnitCube:
        return UniformUnitCube(self._nvars)

    def nvars(self) -> int:
        return self._nvars

    def nsamples(self) -> int:
        return 1

    def __call__(self) -> Tuple[Array, Array]:
        return self._bkd.full((self._nvars, 1), 0.5), self._bkd.ones((1,))


class _GridSequence(Generic[Array, M]):
    """Point i is (-1 + (2i + 1) / 64) in every variable; equal weights."""

    def __init__(self, bkd: Backend[Array], measure: M) -> None:
        self._bkd = bkd
        self._measure = measure
        self._nvars = measure.nvars
        self._next = 0

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def reference_measure(self) -> M:
        return self._measure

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


def _grid(
    bkd: Backend[Array], nvars: int
) -> _GridSequence[Array, UniformSymmetricCube]:
    return _GridSequence(bkd, UniformSymmetricCube(nvars))


def _box(bkd: Backend[Array]) -> BoxTransform[Array]:
    return BoxTransform(bkd.asarray([[0.0, 2.0], [1.0, 4.0]]), bkd)


class TestCubature:
    def test_integrates_uniform_expectation_on_box(self, bkd: Backend[Array]) -> None:
        cubature = Cubature(_LegendreRule(bkd, 2, 3), _box(bkd))

        def fun(samples: Array) -> Array:
            x, y = samples[0:1], samples[1:2]
            return bkd.concatenate([x * y**2, bkd.ones(x.shape)], axis=0)

        # E[x] E[y^2] = 1 * (4^3 - 1) / (3 * 3) = 7 under U[0,2] x U[1,4]
        bkd.assert_allclose(
            cubature.integrate(fun), bkd.asarray([[7.0], [1.0]]), rtol=1e-14
        )

    def test_weights_are_the_reference_rules(self, bkd: Backend[Array]) -> None:
        rule = _LegendreRule(bkd, 2, 3)
        reference_samples: Array
        reference_weights: Array
        reference_samples, reference_weights = rule()
        samples, weights = Cubature(rule, _box(bkd))()
        bkd.assert_allclose(weights, reference_weights, rtol=0.0)
        assert samples.shape == reference_samples.shape == (2, 9)
        assert weights.shape == (9,)

    def test_maps_points_onto_box(self, bkd: Backend[Array]) -> None:
        samples, _ = Cubature(_LegendreRule(bkd, 2, 2), _box(bkd))()
        # 2-point Gauss nodes +-1/sqrt(3) mapped onto [0, 2] and [1, 4]
        root = 1.0 / 3.0**0.5
        bkd.assert_allclose(
            bkd.sort(samples[0]), bkd.asarray([1 - root, 1 - root, 1 + root, 1 + root])
        )
        bkd.assert_allclose(
            bkd.sort(samples[1]),
            bkd.asarray([2.5 - 1.5 * root] * 2 + [2.5 + 1.5 * root] * 2),
        )

    def test_measure_is_pushforward(self, bkd: Backend[Array]) -> None:
        box = _box(bkd)
        measure = Cubature(_LegendreRule(bkd, 2, 3), box).measure()
        assert isinstance(measure, PushforwardMeasure)
        assert measure.reference == UniformSymmetricCube(2)
        assert measure.transform is box

    def test_counts(self, bkd: Backend[Array]) -> None:
        cubature = Cubature(_LegendreRule(bkd, 2, 3), _box(bkd))
        assert cubature.nvars() == 2
        assert cubature.nsamples() == 9

    def test_rejects_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="3 variables"):
            Cubature(_LegendreRule(bkd, 3, 2), _box(bkd))

    def test_rejects_non_rule(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="ReferenceRuleProtocol"):
            Cubature(object(), _box(bkd))  # type: ignore[arg-type]

    def test_rejects_non_transform(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="CubatureTransformProtocol"):
            Cubature(_LegendreRule(bkd, 2, 2), object())  # type: ignore[arg-type]

    def test_rejects_measure_the_transform_cannot_map(
        self, bkd: Backend[Array]
    ) -> None:
        # The ignore is the static half of this test: mypy --strict
        # reports an unused ignore if the pairing ever type-checks.
        with pytest.raises(TypeError, match="UniformUnitCube"):
            Cubature(_UnitCubeRule(bkd, 2), _box(bkd))  # type: ignore[misc]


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

    def test_measure_is_pushforward(self, bkd: Backend[Array]) -> None:
        box = _box(bkd)
        sequence = CubatureSequence(_grid(bkd, 2), box)
        measure = sequence.measure()
        assert measure.reference == UniformSymmetricCube(2)
        assert measure.transform is box
        assert sequence.nvars() == 2

    def test_satisfies_sampler_protocols(self, bkd: Backend[Array]) -> None:
        assert isinstance(_grid(bkd, 2), ReferenceSequenceProtocol)
        sequence = CubatureSequence(_grid(bkd, 2), _box(bkd))
        assert isinstance(sequence, QuadratureSamplerProtocol)

    def test_rejects_nvars_mismatch(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="3 variables"):
            CubatureSequence(_grid(bkd, 3), _box(bkd))

    def test_rejects_non_sequence(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="ReferenceSequenceProtocol"):
            CubatureSequence(_LegendreRule(bkd, 2, 2), _box(bkd))  # type: ignore[arg-type]

    def test_rejects_non_transform(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="CubatureTransformProtocol"):
            CubatureSequence(_grid(bkd, 2), object())  # type: ignore[arg-type]

    def test_rejects_measure_the_transform_cannot_map(
        self, bkd: Backend[Array]
    ) -> None:
        # The ignore is the static half of this test, as for Cubature.
        unit = _GridSequence(bkd, UniformUnitCube(2))
        with pytest.raises(TypeError, match="UniformUnitCube"):
            CubatureSequence(unit, _box(bkd))  # type: ignore[misc]


class TestBoxTransform:
    def test_rejects_bad_shape(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"\(nvars, 2\)"):
            BoxTransform(bkd.asarray([0.0, 1.0]), bkd)

    def test_rejects_empty_interval(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="below"):
            BoxTransform(bkd.asarray([[0.0, 1.0], [2.0, 2.0]]), bkd)

    def test_rejects_wrong_nvars_samples(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match=r"\(2, n\)"):
            _box(bkd).map_from_reference(bkd.zeros((3, 4)))

    def test_rejects_wrong_nvars_reference(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="box has 2"):
            _box(bkd).check_reference(UniformSymmetricCube(3))


class TestReferenceMeasure:
    def test_rejects_nonpositive_nvars(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            ReferenceMeasure(0)

    def test_equality_by_kind_and_nvars(self) -> None:
        assert UniformSymmetricCube(2) == UniformSymmetricCube(2)
        assert UniformSymmetricCube(2) != UniformSymmetricCube(3)
