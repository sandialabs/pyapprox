"""FunctionMarginalizer against closed-form marginals of non-separable functions.

Seam between ``functions.marginalize`` (the marginalizer and its
provider protocol) and ``quadrature.subset_rules`` (the tensor-product
provider). Each case integrates out one or two variables of a function
that does not factor, under the Lebesgue measure on a box or a uniform
probability measure, and compares with the closed form.
"""

import math
from typing import Generic

from pyapprox.functions.marginalize import FunctionMarginalizer
from pyapprox.polynomials.univariate.gauss_rule import AffineGaussRule
from pyapprox.polynomials.univariate.globalpoly.jacobi import LegendrePolynomial1D
from pyapprox.quadrature.box_transform import BoxTransform
from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.pushforward import Cubature
from pyapprox.quadrature.subset_rules import (
    TensorProductSubsetRules,
    lebesgue_box_subset_rules,
)
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.util.backends.protocols import Array, Backend


class _ExpProduct(Generic[Array]):
    """f(x, y, z) = exp(x y z)."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 3

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        return self._bkd.exp(samples[0:1] * samples[1:2] * samples[2:3])


class _Reciprocal(Generic[Array]):
    """f(x, y, z) = 1 / (1 + x + y + z)."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 3

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        return 1.0 / (1.0 + bkd_sum_rows(samples, self._bkd))


class _RationalProduct(Generic[Array]):
    """f(x, y) = 1 / (1 + x y)."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        return 1.0 / (1.0 + samples[0:1] * samples[1:2])


def bkd_sum_rows(samples: Array, bkd: Backend[Array]) -> Array:
    return bkd.sum(samples, axis=0, keepdims=True)


def _unit_box(bkd: Backend[Array], nvars: int) -> Array:
    return bkd.asarray([[0.0, 1.0]] * nvars)


class TestLebesgueClosedForm:
    def test_one_variable_out(self, bkd: Backend[Array]) -> None:
        # int_0^1 exp(x y z) dz = (exp(x y) - 1) / (x y)
        provider = lebesgue_box_subset_rules(_unit_box(bkd, 3), [12, 12, 12], bkd)
        reduced = FunctionMarginalizer(_ExpProduct(bkd), provider).marginalize([0, 1])
        pts = bkd.asarray([[0.2, 0.5, 0.9], [0.3, 0.7, 0.8]])
        xy = pts[0:1] * pts[1:2]
        bkd.assert_allclose(reduced(pts), (bkd.exp(xy) - 1.0) / xy, rtol=1e-12)

    def test_two_variables_out(self, bkd: Backend[Array]) -> None:
        # with a = 1 + x: int_0^1 int_0^1 dy dz / (a + y + z)
        #   = (a+2) ln(a+2) - 2 (a+1) ln(a+1) + a ln a
        provider = lebesgue_box_subset_rules(_unit_box(bkd, 3), [20, 20, 20], bkd)
        reduced = FunctionMarginalizer(_Reciprocal(bkd), provider).marginalize([0])
        xs = [0.1, 0.4, 0.95]
        expected = []
        for x in xs:
            a = 1.0 + x
            expected.append(
                (a + 2.0) * math.log(a + 2.0)
                - 2.0 * (a + 1.0) * math.log(a + 1.0)
                + a * math.log(a)
            )
        bkd.assert_allclose(
            reduced(bkd.asarray([xs])), bkd.asarray([expected]), rtol=1e-12
        )


class TestProbabilityClosedForm:
    def test_uniform_expectation(self, bkd: Backend[Array]) -> None:
        # y ~ U[0, 1]: E_y[1 / (1 + x y)] = ln(1 + x) / x
        factors = [
            Cubature(
                ReferenceRule1D(
                    AffineGaussRule(LegendrePolynomial1D(bkd)),
                    15,
                    UniformSymmetricCube(1),
                    bkd,
                ),
                BoxTransform(bkd.asarray([[0.0, 1.0]]), bkd),
            )
            for _ in range(2)
        ]
        reduced = FunctionMarginalizer(
            _RationalProduct(bkd), TensorProductSubsetRules(factors)
        ).marginalize([0])
        xs = bkd.asarray([[0.25, 0.5, 1.0]])
        bkd.assert_allclose(reduced(xs), bkd.log(1.0 + xs) / xs, rtol=1e-12)
