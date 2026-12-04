"""Cubature over curved domains through the collocation mesh transforms.

Seam between ``quadrature`` (the consumer: ``Cubature`` and its
``CubatureTransformProtocol``) and ``pde.collocation`` (the provider: mesh
transforms mapping [-1, 1]^d onto curved domains). A small adapter
presents a mesh transform as a cubature transform, with no change to
either side.

Quarter annulus 1 <= r <= 2, 0 <= theta <= pi/2. The pushforward of the
uniform measure on [-1, 1]^2 is not uniform on the annulus; the Lebesgue
integral weights the integrand by vol(ref) |det J| at the reference
point, recovered here through ``map_to_reference``.
"""

import math
from typing import Generic, Protocol, Tuple

import pytest

from pyapprox.pde.collocation.mesh.transforms.polar import PolarTransform
from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.change_of_measure import ChangeOfMeasure, Lebesgue
from pyapprox.quadrature.cubature import StroudCdD2
from pyapprox.quadrature.measures import (
    SymmetricCubeMeasure,
    UniformSymmetricCube,
    UniformUnitCube,
)
from pyapprox.quadrature.pushforward import Cubature
from pyapprox.quadrature.tensor_reference import CommonMeasureTensorRule
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.util.backends.protocols import Array, Backend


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
    """Midpoint of [0, 1]^nvars with weight 1."""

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


class _MeshTransform(Protocol, Generic[Array]):
    """A collocation mesh transform, as the adapter below uses it."""

    def bkd(self) -> Backend[Array]: ...

    def ndim(self) -> int: ...

    def map_to_physical(self, reference_pts: Array) -> Array: ...

    def jacobian_determinant(self, reference_pts: Array) -> Array: ...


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

    def log_abs_det_jacobian(self, samples: Array) -> Array:
        bkd = self._transform.bkd()
        det = self._transform.jacobian_determinant(samples)
        return bkd.log(bkd.abs(det))[None, :]


def _polar(bkd: Backend[Array]) -> PolarTransform[Array]:
    return PolarTransform((1.0, 2.0), (0.0, math.pi / 2.0), bkd)


class TestCurvedDomain:
    def test_points_lie_in_annulus(self, bkd: Backend[Array]) -> None:
        cubature = Cubature(
            _LegendreRule(bkd, 2, 5), _MeshTransformAdapter(_polar(bkd))
        )
        samples, weights = cubature()
        radius = bkd.sqrt(bkd.sum(samples**2, axis=0))
        assert bkd.to_bool(bkd.all(radius > 1.0))
        assert bkd.to_bool(bkd.all(radius < 2.0))
        assert bkd.to_bool(bkd.all(samples > 0.0))
        bkd.assert_allclose(bkd.sum(weights, keepdims=True), bkd.ones((1,)))

    def test_lebesgue_integral_through_jacobian(self, bkd: Backend[Array]) -> None:
        polar = _polar(bkd)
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
        polar = _polar(bkd)
        cubature = Cubature(StroudCdD2(bkd, 2), _MeshTransformAdapter(polar))
        area = cubature.integrate(
            lambda x: (
                4.0 * polar.jacobian_determinant(polar.map_to_reference(x))[None, :]
            )
        )
        bkd.assert_allclose(area, bkd.asarray([[3.0 * math.pi / 4.0]]), rtol=1e-13)

    def test_change_of_measure_gives_area(self, bkd: Backend[Array]) -> None:
        # Lebesgue target: w = |det J| / 2^-2; the rule's weights then sum
        # to the area, with no hand-written ratio in the integrand.
        rule = ChangeOfMeasure(
            _LegendreRule(bkd, 2, 20),
            _MeshTransformAdapter(_polar(bkd)),
            Lebesgue(bkd),
        )
        bkd.assert_allclose(
            rule.integrate(
                lambda x: bkd.stack([bkd.ones((x.shape[1],)), x[0]], axis=0)
            ),
            bkd.asarray([[3.0 * math.pi / 4.0], [7.0 / 3.0]]),
            rtol=1e-13,
        )

    def test_rejects_unit_cube_rule(self, bkd: Backend[Array]) -> None:
        adapter = _MeshTransformAdapter(_polar(bkd))
        # The ignore is the static half: mypy --strict reports an unused
        # ignore if this pairing ever type-checks.
        with pytest.raises(TypeError, match="UniformUnitCube"):
            Cubature(_UnitCubeRule(bkd, 2), adapter)  # type: ignore[misc]
