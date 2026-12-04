"""Tests for function dimension reduction.

Tests FunctionMarginalizer (quadrature integration) and
CrossSectionReducer (fixing variables at nominal values).
Pure function tests only (no probability imports).
"""

import pickle
from typing import Callable, Generic, List, Sequence, Tuple

import numpy as np
import pytest

from pyapprox.functions.marginalize import (
    CrossSectionReducer,
    FixedSubsetRules,
    FunctionMarginalizer,
)
from pyapprox.polynomials.univariate.globalpoly.jacobi import (
    JacobiPolynomial1D,
)
from pyapprox.polynomials.univariate.globalpoly.quadrature import (
    GaussQuadratureRule,
)
from pyapprox.quadrature.measures import UniformSymmetricCube
from pyapprox.quadrature.tensor_reference import CommonMeasureTensorRule
from pyapprox.quadrature.univariate_reference import ReferenceRule1D
from pyapprox.util.backends.protocols import Array, Backend


class _AffineRule(Generic[Array]):
    """Wraps a [-1,1] tensor product rule with affine mapping to [lb, ub].

    Used only for testing. Satisfies MeasuredRuleProtocol (Lebesgue on
    the box).
    """

    def __init__(
        self,
        tp_rule: CommonMeasureTensorRule[Array, UniformSymmetricCube],
        lb: Array,
        ub: Array,
        bkd: Backend[Array],
    ):
        self._bkd = bkd
        raw_samples, raw_weights = tp_rule()
        nvars = raw_samples.shape[0]
        # Affine map each dimension: x = (ub-lb)/2 * t + (ub+lb)/2
        half_width = (ub - lb) / 2.0
        center = (ub + lb) / 2.0
        self._samples = half_width[:, None] * raw_samples + center[:, None]
        # Legendre weights integrate probability measure (1/2)dx on [-1,1],
        # so sum(w_i) = 1. For Lebesgue integral on [lb, ub]:
        # int_lb^ub f(x) dx = (ub-lb) * sum(w_i * f(map(t_i)))
        width = ub - lb
        weight_scale = bkd.prod(width)
        self._weights = raw_weights * weight_scale
        self._nvars = nvars

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._nvars

    def nsamples(self) -> int:
        return self._samples.shape[1]

    def __call__(self) -> Tuple[Array, Array]:
        return self._bkd.copy(self._samples), self._bkd.copy(self._weights)

    def measure(self) -> str:
        return "lebesgue on box"

    def integrate(self, func: Callable[[Array], Array]) -> Array:
        values = func(self._samples)
        return self._bkd.dot(values, self._weights)[:, None]


class _TestQuadratureFactory(Generic[Array]):
    """Test quadrature factory using Gauss-Legendre + affine mapping."""

    def __init__(
        self,
        npoints_1d: List[int],
        domain: Array,
        bkd: Backend[Array],
    ):
        self._npoints_1d = npoints_1d
        self._domain = domain
        self._bkd = bkd
        legendre = JacobiPolynomial1D(0.0, 0.0, bkd)
        self._quad_rule = GaussQuadratureRule(legendre)

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def __call__(self, integrate_indices: Sequence[int]) -> _AffineRule[Array]:
        tp = CommonMeasureTensorRule(
            [
                ReferenceRule1D(
                    self._quad_rule,
                    self._npoints_1d[i],
                    UniformSymmetricCube(1),
                    self._bkd,
                )
                for i in integrate_indices
            ]
        )
        lb = self._bkd.asarray([float(self._domain[i, 0]) for i in integrate_indices])
        ub = self._bkd.asarray([float(self._domain[i, 1]) for i in integrate_indices])
        return _AffineRule(tp, lb, ub, self._bkd)


class _PolynomialFunction3D(Generic[Array]):
    """f(x,y,z) = x*y*z. Satisfies FunctionProtocol."""

    def __init__(self, bkd: Backend[Array]):
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 3

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        x, y, z = samples[0:1, :], samples[1:2, :], samples[2:3, :]
        return x * y * z


class _MultiQoIFunction2D(Generic[Array]):
    """f(x,y) = [[x*y], [x+y]]. nqoi=2."""

    def __init__(self, bkd: Backend[Array]):
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return 2

    def nqoi(self) -> int:
        return 2

    def __call__(self, samples: Array) -> Array:
        x, y = samples[0:1, :], samples[1:2, :]
        return self._bkd.concatenate([x * y, x + y], axis=0)


class TestFunctionMarginalizer:
    def test_marginalize_3d_to_2d(self, bkd) -> None:
        """f(x,y,z) = x*y*z on [0,1]^3, integrate out z -> 0.5*x*y."""
        func = _PolynomialFunction3D(bkd)
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([5, 5, 5], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        marg_2d = marginalizer.marginalize([0, 1])
        assert marg_2d.nvars() == 2
        assert marg_2d.nqoi() == 1

        test_pts = bkd.asarray([[0.2, 0.5, 0.8], [0.3, 0.7, 0.9]])
        result = marg_2d(test_pts)
        expected = 0.5 * test_pts[0:1, :] * test_pts[1:2, :]
        bkd.assert_allclose(result, expected, rtol=1e-12)

    def test_marginalize_3d_to_1d(self, bkd) -> None:
        """f(x,y,z) = x*y*z on [0,1]^3, integrate out y,z -> 0.25*x."""
        func = _PolynomialFunction3D(bkd)
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([5, 5, 5], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        marg_1d = marginalizer.marginalize([0])
        assert marg_1d.nvars() == 1
        assert marg_1d.nqoi() == 1

        test_pts = bkd.asarray([[0.1, 0.3, 0.5, 0.7, 0.9]])
        result = marg_1d(test_pts)
        expected = 0.25 * test_pts
        bkd.assert_allclose(result, expected, rtol=1e-12)

    def test_marginalize_non_contiguous_indices(self, bkd) -> None:
        """f(x,y,z) = x*y*z on [0,1]^3, keep [0,2] integrate out y -> 0.5*x*z."""
        func = _PolynomialFunction3D(bkd)
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([5, 5, 5], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        marg_xz = marginalizer.marginalize([0, 2])
        assert marg_xz.nvars() == 2

        # Input: (2, nsamples) where dim 0 = x, dim 1 = z
        test_pts = bkd.asarray([[0.2, 0.6], [0.4, 0.8]])
        result = marg_xz(test_pts)
        expected = 0.5 * test_pts[0:1, :] * test_pts[1:2, :]
        bkd.assert_allclose(result, expected, rtol=1e-12)

    def test_marginalize_multi_qoi(self, bkd) -> None:
        """f(x,y) = [[x*y], [x+y]] on [0,1]^2, integrate out y."""
        func = _MultiQoIFunction2D(bkd)
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([5, 5], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        marg_1d = marginalizer.marginalize([0])
        assert marg_1d.nvars() == 1
        assert marg_1d.nqoi() == 2

        test_pts = bkd.asarray([[0.2, 0.5, 0.8]])
        result = marg_1d(test_pts)
        # int_0^1 x*y dy = 0.5*x, int_0^1 (x+y) dy = x + 0.5
        expected_q0 = 0.5 * test_pts
        expected_q1 = test_pts + 0.5
        expected = bkd.concatenate([expected_q0, expected_q1], axis=0)
        bkd.assert_allclose(result, expected, rtol=1e-12)

    def test_keep_all_variables(self, bkd) -> None:
        """Marginalizing with keep_indices = all recovers original."""
        func = _PolynomialFunction3D(bkd)
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([5, 5, 5], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        marg_all = marginalizer.marginalize([0, 1, 2])
        assert marg_all.nvars() == 3

        test_pts = bkd.asarray([[0.2, 0.5], [0.3, 0.7], [0.4, 0.9]])
        result = marg_all(test_pts)
        expected = func(test_pts)
        bkd.assert_allclose(result, expected, rtol=1e-14)

    def test_output_shape(self, bkd) -> None:
        """Verify output shapes for various nsamples."""
        func = _PolynomialFunction3D(bkd)
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([3, 3, 3], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        for nsamples in [1, 5, 10]:
            marg_1d = marginalizer.marginalize([1])
            test_pts = bkd.asarray(np.random.uniform(0, 1, (1, nsamples)))
            result = marg_1d(test_pts)
            assert result.shape == (1, nsamples)

    def test_non_unit_domain(self, bkd) -> None:
        """Test marginalization on non-[0,1] domain."""
        func = _PolynomialFunction3D(bkd)
        domain = bkd.asarray([[1.0, 3.0], [2.0, 4.0], [0.0, 1.0]])
        factory = _TestQuadratureFactory([5, 5, 5], domain, bkd)
        marginalizer = FunctionMarginalizer(func, factory)

        marg_1d = marginalizer.marginalize([0])
        # int_{2}^{4} int_{0}^{1} x*y*z dz dy = x * (4^2-2^2)/2 * 0.5 = x * 3.0
        test_pts = bkd.asarray([[1.5, 2.0, 2.5]])
        result = marg_1d(test_pts)
        expected = 3.0 * test_pts
        bkd.assert_allclose(result, expected, rtol=1e-12)

    def test_integrated_measure_comes_from_the_rule(self, bkd: Backend[Array]) -> None:
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        marginalizer = FunctionMarginalizer(
            _PolynomialFunction3D(bkd), _TestQuadratureFactory([3, 3, 3], domain, bkd)
        )
        assert marginalizer.integrated_measure([0]) == "lebesgue on box"
        with pytest.raises(ValueError, match="nothing integrated"):
            marginalizer.integrated_measure([0, 1, 2])

    def test_fixed_subset_rules(self, bkd: Backend[Array]) -> None:
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [2.0, 4.0]])
        rule = _TestQuadratureFactory([5, 5, 5], domain, bkd)([2])
        marginalizer = FunctionMarginalizer(
            _PolynomialFunction3D(bkd), FixedSubsetRules([2], rule, bkd)
        )
        # int_2^4 z dz = 6, so the reduced function is 6 x y
        test_pts = bkd.asarray([[0.2, 0.5], [0.3, 0.7]])
        bkd.assert_allclose(
            marginalizer.marginalize([0, 1])(test_pts),
            6.0 * test_pts[0:1] * test_pts[1:2],
            rtol=1e-12,
        )
        with pytest.raises(ValueError, match=r"covers variables \[2\]"):
            marginalizer.marginalize([2])

    def test_reduced_function_pickles(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        domain = bkd.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        reduced = FunctionMarginalizer(
            _PolynomialFunction3D(bkd), _TestQuadratureFactory([4, 4, 4], domain, bkd)
        ).marginalize([0, 2])
        restored = pickle.loads(pickle.dumps(reduced))
        pts = bkd.asarray([[0.2, 0.6], [0.3, 0.9]])
        bkd.assert_allclose(restored(pts), reduced(pts), rtol=0.0)

    def test_rejects_non_provider(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="SubsetRuleProviderProtocol"):
            FunctionMarginalizer(
                _PolynomialFunction3D(bkd),
                object(),  # type: ignore[arg-type]
            )

    def test_fixed_subset_rules_rejects_non_rule(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="MeasuredIntegratorProtocol"):
            FixedSubsetRules([0], object(), bkd)  # type: ignore[arg-type]


class TestCrossSectionReducer:
    def test_reduced_function_pickles(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        reducer = CrossSectionReducer(
            _PolynomialFunction3D(bkd), bkd.asarray([0.5, 0.4, 0.6]), bkd
        )
        reduced = reducer.reduce([0])
        restored = pickle.loads(pickle.dumps(reduced))
        pts = bkd.asarray([[0.2, 0.7]])
        bkd.assert_allclose(restored(pts), reduced(pts), rtol=0.0)

    def test_cross_section_3d_to_1d(self, bkd) -> None:
        """f(x,y,z)=x*y*z, fix y=0.4 z=0.6 -> f(x)=0.24*x."""
        func = _PolynomialFunction3D(bkd)
        nominal = bkd.asarray([0.0, 0.4, 0.6])
        reducer = CrossSectionReducer(func, nominal, bkd)

        reduced = reducer.reduce([0])
        assert reduced.nvars() == 1
        assert reduced.nqoi() == 1

        test_pts = bkd.asarray([[0.1, 0.5, 0.9]])
        result = reduced(test_pts)
        expected = 0.24 * test_pts
        bkd.assert_allclose(result, expected, rtol=1e-14)

    def test_cross_section_3d_to_2d(self, bkd) -> None:
        """f(x,y,z)=x*y*z, fix z=0.5 -> f(x,y)=0.5*x*y."""
        func = _PolynomialFunction3D(bkd)
        nominal = bkd.asarray([0.0, 0.0, 0.5])
        reducer = CrossSectionReducer(func, nominal, bkd)

        reduced = reducer.reduce([0, 1])
        assert reduced.nvars() == 2

        test_pts = bkd.asarray([[0.2, 0.8], [0.3, 0.7]])
        result = reduced(test_pts)
        expected = 0.5 * test_pts[0:1] * test_pts[1:2]
        bkd.assert_allclose(result, expected, rtol=1e-14)

    def test_cross_section_non_contiguous(self, bkd) -> None:
        """f(x,y,z)=x*y*z, keep [0,2] fix y=0.3 -> f(x,z)=0.3*x*z."""
        func = _PolynomialFunction3D(bkd)
        nominal = bkd.asarray([0.0, 0.3, 0.0])
        reducer = CrossSectionReducer(func, nominal, bkd)

        reduced = reducer.reduce([0, 2])
        test_pts = bkd.asarray([[0.4, 0.6], [0.5, 0.8]])
        result = reduced(test_pts)
        expected = 0.3 * test_pts[0:1] * test_pts[1:2]
        bkd.assert_allclose(result, expected, rtol=1e-14)

    def test_cross_section_keep_all(self, bkd) -> None:
        """Keeping all variables recovers original function."""
        func = _PolynomialFunction3D(bkd)
        nominal = bkd.asarray([0.5, 0.5, 0.5])
        reducer = CrossSectionReducer(func, nominal, bkd)

        reduced = reducer.reduce([0, 1, 2])
        test_pts = bkd.asarray([[0.2, 0.5], [0.3, 0.7], [0.4, 0.9]])
        result = reduced(test_pts)
        expected = func(test_pts)
        bkd.assert_allclose(result, expected, rtol=1e-14)

    def test_cross_section_multi_qoi(self, bkd) -> None:
        """f(x,y) = [[x*y], [x+y]], fix y=0.6 -> [[0.6*x], [x+0.6]]."""
        func = _MultiQoIFunction2D(bkd)
        nominal = bkd.asarray([0.0, 0.6])
        reducer = CrossSectionReducer(func, nominal, bkd)

        reduced = reducer.reduce([0])
        assert reduced.nvars() == 1
        assert reduced.nqoi() == 2

        test_pts = bkd.asarray([[0.2, 0.5, 0.8]])
        result = reduced(test_pts)
        expected_q0 = 0.6 * test_pts
        expected_q1 = test_pts + 0.6
        expected = bkd.concatenate([expected_q0, expected_q1], axis=0)
        bkd.assert_allclose(result, expected, rtol=1e-14)
