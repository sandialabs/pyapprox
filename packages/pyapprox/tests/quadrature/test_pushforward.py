"""Cubature as a reference rule pushed forward by a transform.

The weights of a pushforward are the reference rule's, unchanged: a
Gauss-Legendre tensor rule on [-1, 1]^2 mapped onto a box integrates
against the uniform probability measure on that box. A rule whose
reference measure the transform does not accept is rejected by mypy and,
at runtime, by ``check_reference``.
"""

import math
from typing import Generic, Protocol, Tuple

import pytest

from pyapprox.pde.collocation.mesh.transforms.polar import PolarTransform
from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.cubature import StroudCdD2
from pyapprox.quadrature.measures import (
    ReferenceMeasure,
    SymmetricCubeMeasure,
    UniformSymmetricCube,
    UniformUnitCube,
)
from pyapprox.quadrature.pushforward import Cubature, PushforwardMeasure
from pyapprox.quadrature.tensor_product import TensorProductQuadratureRule
from pyapprox.util.backends.protocols import Array, Backend


class _LegendreRule(Generic[Array]):
    """Gauss-Legendre tensor rule on [-1, 1]^nvars, probability weights."""

    def __init__(self, bkd: Backend[Array], nvars: int, npoints: int) -> None:
        self._bkd = bkd
        self._nvars = nvars
        rules = [AffineGaussRule(LegendrePolynomial1D(bkd)) for _ in range(nvars)]
        self._rule = TensorProductQuadratureRule(bkd, rules, [npoints] * nvars)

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


class _MeshTransform(Protocol, Generic[Array]):
    """A collocation mesh transform, as the adapter below uses it."""

    def bkd(self) -> Backend[Array]: ...

    def ndim(self) -> int: ...

    def map_to_physical(self, reference_pts: Array) -> Array: ...


class _MeshTransformAdapter(Generic[Array]):
    """Presents a collocation mesh transform as a cubature transform."""

    def __init__(self, transform: _MeshTransform[Array]) -> None:
        self._transform = transform

    def bkd(self) -> Backend[Array]:
        return self._transform.bkd()

    def nvars(self) -> int:
        return self._transform.ndim()

    def check_reference(self, reference: SymmetricCubeMeasure) -> None:
        if not isinstance(reference, SymmetricCubeMeasure):
            raise TypeError(f"expected a measure on [-1, 1]^d, got {reference!r}")

    def map_from_reference(self, samples: Array) -> Array:
        return self._transform.map_to_physical(samples)


class TestCurvedDomain:
    """A collocation polar transform as the cubature's transform.

    Quarter annulus 1 <= r <= 2, 0 <= theta <= pi/2. The pushforward of
    the uniform measure on [-1, 1]^2 is not uniform on the annulus; the
    Lebesgue integral weights the integrand by vol(ref) |det J| at the
    reference point, recovered here through ``map_to_reference``.
    """

    def _polar(self, bkd: Backend[Array]) -> PolarTransform[Array]:
        return PolarTransform((1.0, 2.0), (0.0, math.pi / 2.0), bkd)

    def test_points_lie_in_annulus(self, bkd: Backend[Array]) -> None:
        cubature = Cubature(
            _LegendreRule(bkd, 2, 5), _MeshTransformAdapter(self._polar(bkd))
        )
        samples, weights = cubature()
        radius = bkd.sqrt(bkd.sum(samples**2, axis=0))
        assert bkd.to_bool(bkd.all(radius > 1.0))
        assert bkd.to_bool(bkd.all(radius < 2.0))
        assert bkd.to_bool(bkd.all(samples > 0.0))
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.ones((1,)))

    def test_lebesgue_integral_through_jacobian(self, bkd: Backend[Array]) -> None:
        polar = self._polar(bkd)
        cubature = Cubature(_LegendreRule(bkd, 2, 20), _MeshTransformAdapter(polar))
        reference_volume = 4.0

        def lebesgue(samples: Array) -> Array:
            ratio = reference_volume * polar.jacobian_determinant(
                polar.map_to_reference(samples)
            )
            values = bkd.stack([bkd.ones((samples.shape[1],)), samples[0]], axis=0)
            return values * ratio[None, :]

        # area = (pi/2)(2^2 - 1^2)/2 = 3 pi / 4; int x = (7/3) sin(pi/2) = 7/3
        bkd.assert_allclose(
            cubature.integrate(lebesgue),
            bkd.asarray([[3.0 * math.pi / 4.0], [7.0 / 3.0]]),
            rtol=1e-13,
        )

    def test_stroud_on_annulus_area(self, bkd: Backend[Array]) -> None:
        # det J = r * (1/2) * (pi/4) is linear in the reference radius,
        # so the degree-2 Stroud rule gets the area exactly.
        polar = self._polar(bkd)
        cubature = Cubature(StroudCdD2(bkd, 2), _MeshTransformAdapter(polar))
        area = cubature.integrate(
            lambda x: (
                4.0 * polar.jacobian_determinant(polar.map_to_reference(x))[None, :]
            )
        )
        bkd.assert_allclose(area, bkd.asarray([[3.0 * math.pi / 4.0]]), rtol=1e-13)

    def test_rejects_unit_cube_rule(self, bkd: Backend[Array]) -> None:
        adapter = _MeshTransformAdapter(self._polar(bkd))
        with pytest.raises(TypeError, match="UniformUnitCube"):
            Cubature(_UnitCubeRule(bkd, 2), adapter)  # type: ignore[misc]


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
