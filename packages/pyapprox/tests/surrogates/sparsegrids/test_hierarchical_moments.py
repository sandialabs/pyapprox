"""Tests for HierarchicalMoments.

The hierarchical mean is the inner product of the surpluses with the
hierarchical quadrature weights, both of which the surrogate already
holds. The weights are under the uniform probability measure on the
bases' bounds, so the mean is an expectation on any box. Tested against
that definition and against analytic expectations on targets the basis
reproduces exactly, on the unit box and on boxes of other widths.
"""

from typing import Callable, Tuple

import pytest

from pyapprox.functions.fromcallable.function import (
    FunctionFromCallable,
)
from pyapprox.multiindex.admissibility import (
    MaxLevelCriteria,
)
from pyapprox.surrogates.sparsegrids.basis.hierarchical_basis_1d import (
    HierarchicalBasis1D,
)
from pyapprox.surrogates.sparsegrids.hierarchical.hierarchical_fitter import (
    SingleFidelityHierarchicalFitter,
)
from pyapprox.surrogates.sparsegrids.hierarchical.hierarchical_surrogate import (
    HierarchicalSurrogate,
)
from pyapprox.surrogates.sparsegrids.statistics.hierarchical_moments import (
    HierarchicalMoments,
)
from pyapprox.util.backends.protocols import Array, Backend


def _fit(
    bkd: Backend[Array],
    fun: Callable[[Array], Array],
    nvars: int = 1,
    p_max: int = 2,
    max_level: int = 3,
    max_steps: int = 50,
    bounds: Tuple[float, float] = (0.0, 1.0),
) -> HierarchicalSurrogate[Array]:
    bases_1d = [
        HierarchicalBasis1D(bkd, bounds=bounds, p_max=p_max, boundary_mode="include")
        for _ in range(nvars)
    ]
    admis = MaxLevelCriteria(max_level=max_level, pnorm=1.0, bkd=bkd)
    fitter = SingleFidelityHierarchicalFitter(bkd, bases_1d, admis)
    return fitter.refine_to_tolerance(
        FunctionFromCallable(1, nvars, fun, bkd),
        tol=1e-15,
        max_steps=max_steps,
    ).surrogate


def _identity(x: Array) -> Array:
    return x


def _square(x: Array) -> Array:
    return x**2


def _sum_of_two(x: Array) -> Array:
    return x[0:1, :] + x[1:2, :]


def _product_of_two(x: Array) -> Array:
    return x[0:1, :] * x[1:2, :]


class TestHierarchicalMoments:
    """mean = surpluses . quad_weights, an expectation on any box."""

    def test_matches_its_definition(self, bkd: Backend[Array]) -> None:
        """Against the inner product computed in the test."""
        surrogate = _fit(bkd, _square)
        expected = bkd.dot(surrogate.surpluses(), surrogate.quad_weights())
        bkd.assert_allclose(HierarchicalMoments(surrogate).mean(), expected, rtol=1e-12)

    @pytest.mark.parametrize("p_max", [1, 2])
    def test_mean_of_linear(self, bkd: Backend[Array], p_max: int) -> None:
        """E[x] = 1/2 on [0,1]."""
        surrogate = _fit(bkd, _identity, p_max=p_max, max_level=2)
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([0.5]),
            atol=1e-14,
        )

    def test_mean_of_quadratic(self, bkd: Backend[Array]) -> None:
        """E[x^2] = 1/3 on [0,1], exact once p_max is 2."""
        surrogate = _fit(bkd, _square, p_max=2)
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([1.0 / 3.0]),
            atol=1e-13,
        )

    def test_mean_in_two_dimensions(self, bkd: Backend[Array]) -> None:
        """E[x + y] = 1 on [0,1]^2."""
        surrogate = _fit(bkd, _sum_of_two, nvars=2, p_max=1, max_level=3)
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([1.0]),
            atol=1e-13,
        )

    @pytest.mark.parametrize("p_max", [1, 2])
    def test_mean_on_wider_interval(self, bkd: Backend[Array], p_max: int) -> None:
        """E[x] = 1 for x ~ U[0, 2]; the box integral would be 2."""
        surrogate = _fit(bkd, _identity, p_max=p_max, max_level=2, bounds=(0.0, 2.0))
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([1.0]),
            atol=1e-13,
        )

    def test_mean_of_quadratic_on_symmetric_interval(self, bkd: Backend[Array]) -> None:
        """E[x^2] = 1/3 for x ~ U[-1, 1]; the box integral would be 2/3."""
        surrogate = _fit(bkd, _square, p_max=2, bounds=(-1.0, 1.0))
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([1.0 / 3.0]),
            atol=1e-13,
        )

    def test_mean_on_symmetric_square(self, bkd: Backend[Array]) -> None:
        """E[x + y] = 0 and E[xy + 1] = 1 on (-1,1)^2; the box integral of
        xy + 1 would be 4."""
        surrogate = _fit(
            bkd, _sum_of_two, nvars=2, p_max=1, max_level=3, bounds=(-1.0, 1.0)
        )
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([0.0]),
            atol=1e-13,
        )

        def shifted_product(x: Array) -> Array:
            return _product_of_two(x) + 1.0

        surrogate = _fit(
            bkd, shifted_product, nvars=2, p_max=1, max_level=3, bounds=(-1.0, 1.0)
        )
        bkd.assert_allclose(
            HierarchicalMoments(surrogate).mean(),
            bkd.asarray([1.0]),
            atol=1e-13,
        )

    def test_memoizes(self, bkd: Backend[Array]) -> None:
        surrogate = _fit(bkd, _square)
        moments = HierarchicalMoments(surrogate)
        assert moments.mean() is moments.mean()
