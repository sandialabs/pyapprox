"""Least orthogonal interpolation: the fitter and the growing interpolant.

The interpolant must interpolate, lie in the least space of the points
(lowest degree first, so polynomials of low degree are reproduced and a
unisolvent set gives the total-degree interpolant), be invariant to an
orthogonal change of basis within a degree but not to a change of the
measure the basis is orthonormal for, and not depend on row weights.
"""

from typing import Generic, List, Optional, Self, Tuple

import numpy as np
import pytest

from pyapprox.multiindex import compute_hyperbolic_indices
from pyapprox.polynomials.leja import ChristoffelWeighting
from pyapprox.polynomials.leja.interpolation_system import (
    FixedBlocking,
    TotalDegreeBlocking,
)
from pyapprox.polynomials.leja.protocols import LejaWeightingProtocol
from pyapprox.probability import UniformMarginal
from pyapprox.probability.univariate.beta import BetaMarginal
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.affine.expansions import BasisExpansion
from pyapprox.surrogates.affine.expansions.fitters import DirectSolverResult
from pyapprox.surrogates.affine.expansions.fitters.least_interpolation import (
    LeastInterpolant,
    LeastInterpolationFitter,
)
from pyapprox.surrogates.pairing.marginal_bases import create_bases_1d
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend


def polynomial(
    bkd: Backend[Array], nvars: int, degree: int, beta: bool = False, nqoi: int = 1
) -> Tuple[BasisExpansion[Array], TotalDegreeBlocking[Array]]:
    """A total-degree expansion orthonormal for the uniform (or a Beta)
    measure on [-1, 1], with its degree blocks."""
    marginal = (
        BetaMarginal(2.0, 5.0, bkd, lb=-1.0, ub=1.0)
        if beta
        else UniformMarginal(-1.0, 1.0, bkd)
    )
    indices = compute_hyperbolic_indices(nvars, degree, 1.0, bkd)
    basis = OrthonormalPolynomialBasis(
        create_bases_1d([marginal] * nvars, bkd), bkd, indices
    )
    return BasisExpansion(basis, bkd, nqoi=nqoi), TotalDegreeBlocking(basis)


def uniform(nvars: int, nsamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, (nvars, nsamples))


def normal(shape: Tuple[int, ...], seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape)


class RotatedExpansion(Generic[Array]):
    """``expansion``'s basis times an orthogonal ``rotation``: the same
    function with coefficients ``c`` as ``expansion`` with ``rotation @ c``."""

    def __init__(self, expansion: BasisExpansion[Array], rotation: Array) -> None:
        self._expansion = expansion
        self._rotation = rotation

    def bkd(self) -> Backend[Array]:
        return self._expansion.bkd()

    def nterms(self) -> int:
        return self._expansion.nterms()

    def basis_matrix(self, samples: Array) -> Array:
        return self._expansion.basis_matrix(samples) @ self._rotation

    def with_params(self, params: Array) -> Self:
        return type(self)(
            self._expansion.with_params(self._rotation @ params), self._rotation
        )

    def __call__(self, samples: Array) -> Array:
        return self._expansion(samples)


class DensityWeighting(Generic[Array]):
    """Weights ``exp(-x - 2 y^2)``, a density in two variables."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def __call__(self, samples: Array, basis_values: Array) -> Array:
        return self._bkd.exp(-samples[0] - 2.0 * samples[1] ** 2)[:, None]

    def jacobian(
        self, samples: Array, basis_values: Array, basis_jacobians: Array
    ) -> Array:
        raise NotImplementedError("not needed to interpolate given points")


class TrigExpansion(Generic[Array]):
    """``1, cos x, sin x, ..., cos kx, sin kx`` on one variable."""

    def __init__(
        self, bkd: Backend[Array], degree: int, coef: Optional[Array] = None
    ) -> None:
        self._bkd = bkd
        self._degree = degree
        self._coef = bkd.zeros((self.nterms(), 1)) if coef is None else coef

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nterms(self) -> int:
        return 2 * self._degree + 1

    def basis_matrix(self, samples: Array) -> Array:
        x = samples[0]
        columns = [self._bkd.ones(x.shape, dtype=x.dtype)]
        for kk in range(1, self._degree + 1):
            columns += [self._bkd.cos(kk * x), self._bkd.sin(kk * x)]
        return self._bkd.stack(columns, axis=1)

    def with_params(self, params: Array) -> Self:
        return type(self)(self._bkd, self._degree, params)

    def __call__(self, samples: Array) -> Array:
        return (self.basis_matrix(samples) @ self._coef).T


class TestLeastInterpolationFitter:
    @pytest.mark.parametrize("nvars, degree", [(2, 7), (3, 4)])
    def test_interpolates_at_random_points(
        self, bkd: Backend[Array], nvars: int, degree: int
    ) -> None:
        expansion, blocking = polynomial(bkd, nvars, degree, nqoi=2)
        samples = bkd.asarray(uniform(nvars, 30, 1))
        values = bkd.asarray(normal((2, 30), 2))
        result = LeastInterpolationFitter(bkd, blocking).fit(expansion, samples, values)
        assert isinstance(result, DirectSolverResult)
        assert tuple(result.params().shape) == (expansion.nterms(), 2)
        bkd.assert_allclose(result(samples), values, atol=1e-8)

    def test_one_variable_is_lagrange_interpolation(self, bkd: Backend[Array]) -> None:
        """N points in one variable give the polynomial of degree N - 1,
        however many functions the basis has beyond it."""
        x, y = uniform(1, 6, 3), normal((6,), 4)
        expansion, blocking = polynomial(bkd, 1, 9)
        result = LeastInterpolationFitter(bkd, blocking).fit(
            expansion, bkd.asarray(x), bkd.asarray(y)
        )
        test = uniform(1, 50, 5)
        lagrange = np.polynomial.polynomial.polyval(
            test[0], np.polynomial.polynomial.polyfit(x[0], y, 5)
        )
        bkd.assert_allclose(
            result(bkd.asarray(test))[0], bkd.asarray(lagrange), atol=1e-8
        )

    def test_unisolvent_points_give_the_total_degree_interpolant(
        self, bkd: Backend[Array]
    ) -> None:
        """10 random points are unisolvent for degree 3 in two variables:
        a degree-5 basis gives the square degree-3 solve, zero beyond."""
        samples = bkd.asarray(uniform(2, 10, 6))
        values = bkd.asarray(normal((1, 10), 7))
        expansion, blocking = polynomial(bkd, 2, 5)
        result = LeastInterpolationFitter(bkd, blocking).fit(expansion, samples, values)
        cubic, _ = polynomial(bkd, 2, 3)
        exact = bkd.solve(cubic.basis_matrix(samples), values.T)
        bkd.assert_allclose(result.params()[:10], exact, atol=1e-9)
        bkd.assert_allclose(result.params()[10:], bkd.zeros((11, 1)), atol=0.0)

    def test_reproduces_polynomials_of_low_degree(self, bkd: Backend[Array]) -> None:
        cubic, _ = polynomial(bkd, 2, 3)
        target = cubic.with_params(bkd.asarray(normal((10, 1), 8)))
        samples = bkd.asarray(uniform(2, 14, 9))
        expansion, blocking = polynomial(bkd, 2, 6)
        result = LeastInterpolationFitter(bkd, blocking).fit(
            expansion, samples, target(samples)
        )
        test = bkd.asarray(uniform(2, 40, 10))
        bkd.assert_allclose(result(test), target(test), atol=1e-8)

    def test_invariant_to_rotation_within_each_degree(
        self, bkd: Backend[Array]
    ) -> None:
        """8 points end inside the degree-3 block, so the choice within it
        matters; an orthogonal change of basis there must not change it."""
        expansion, blocking = polynomial(bkd, 2, 4)
        blocks = [
            np.linalg.qr(normal((width, width), 11 + ii))[0]
            for ii, width in enumerate(blocking.widths(expansion.nterms()))
        ]
        rotation = np.zeros((15, 15))
        start = 0
        for block in blocks:
            stop = start + block.shape[0]
            rotation[start:stop, start:stop] = block
            start = stop
        rotated = RotatedExpansion(expansion, bkd.asarray(rotation))
        samples = bkd.asarray(uniform(2, 8, 12))
        values = bkd.asarray(normal((1, 8), 13))
        fitter = LeastInterpolationFitter(bkd, blocking)
        plain = fitter.fit(expansion, samples, values)
        turned = fitter.fit(rotated, samples, values)
        test = bkd.asarray(uniform(2, 40, 14))
        bkd.assert_allclose(turned(test), plain(test), atol=1e-9)

    def test_interpolant_depends_on_the_measure(self, bkd: Backend[Array]) -> None:
        """The wrong-model control: 4 points end inside the degree-2
        block, whose least part depends on the measure the basis is
        orthonormal for; both interpolate, but they differ."""
        samples = bkd.asarray(uniform(2, 4, 15))
        values = bkd.asarray(normal((1, 4), 16))
        fits = []
        for beta in (False, True):
            expansion, blocking = polynomial(bkd, 2, 3, beta=beta)
            fit = LeastInterpolationFitter(bkd, blocking).fit(
                expansion, samples, values
            )
            bkd.assert_allclose(fit(samples), values, atol=1e-9)
            fits.append(fit)
        test = bkd.asarray(uniform(2, 40, 17))
        gap = bkd.to_float(bkd.max(bkd.abs(fits[0](test) - fits[1](test))))
        assert gap > 1e-2

    def test_too_small_an_index_set_raises(self, bkd: Backend[Array]) -> None:
        expansion, blocking = polynomial(bkd, 2, 2)
        samples = bkd.asarray(uniform(2, 10, 18))
        with pytest.raises(ValueError, match="only 6 of 10"):
            LeastInterpolationFitter(bkd, blocking).fit(
                expansion, samples, bkd.asarray(normal((1, 10), 19))
            )

    def test_rejects_objects_without_the_protocols(self, bkd: Backend[Array]) -> None:
        expansion, blocking = polynomial(bkd, 2, 2)
        with pytest.raises(TypeError, match="ColumnBlockingProtocol"):
            LeastInterpolationFitter(bkd, object())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="LeastInterpolationExpansionProtocol"):
            LeastInterpolationFitter(bkd, blocking).fit(
                object(),  # type: ignore[arg-type]
                bkd.asarray(uniform(2, 3, 20)),
                bkd.asarray(normal((1, 3), 21)),
            )

    @pytest.mark.parametrize("kind", ["density", "christoffel"])
    def test_row_weights_leave_the_interpolant(
        self, bkd: Backend[Array], kind: str
    ) -> None:
        expansion, blocking = polynomial(bkd, 2, 5, nqoi=2)
        samples = bkd.asarray(uniform(2, 17, 22))
        values = bkd.asarray(normal((2, 17), 23))
        weighting: LejaWeightingProtocol[Array] = ChristoffelWeighting(bkd)
        if kind == "density":
            weighting = DensityWeighting(bkd)
        plain = LeastInterpolationFitter(bkd, blocking).fit(expansion, samples, values)
        weighted = LeastInterpolationFitter(bkd, blocking, weighting=weighting).fit(
            expansion, samples, values
        )
        bkd.assert_allclose(weighted.params(), plain.params(), atol=1e-10)

    def test_trigonometric_basis_with_fixed_blocks(self, bkd: Backend[Array]) -> None:
        """Five points fill the frequency-2 block: the unique trigonometric
        interpolant. Four end inside it and still interpolate."""
        expansion = TrigExpansion(bkd, 3)
        fitter = LeastInterpolationFitter(bkd, FixedBlocking([1, 2, 2, 2]))
        x = np.random.default_rng(24).uniform(0.0, 2.0 * np.pi, (1, 5))
        values = bkd.asarray(normal((1, 5), 25))
        odd = fitter.fit(expansion, bkd.asarray(x), values)
        exact = bkd.solve(TrigExpansion(bkd, 2).basis_matrix(bkd.asarray(x)), values.T)
        bkd.assert_allclose(odd.params()[:5], exact, atol=1e-9)
        bkd.assert_allclose(odd.params()[5:], bkd.zeros((2, 1)), atol=0.0)
        even = fitter.fit(expansion, bkd.asarray(x[:, :4]), values[:, :4])
        bkd.assert_allclose(even(bkd.asarray(x[:, :4])), values[:, :4], atol=1e-9)
        bkd.assert_allclose(even.params()[5:], bkd.zeros((2, 1)), atol=0.0)


def test_coefficients_are_differentiable_in_the_data(
    autodiff_bkd: AutodiffBackend[Array],
) -> None:
    """With 10 points unisolvent for degree 3, the coefficients are the
    inverse Vandermonde matrix applied to the data."""
    bkd = autodiff_bkd
    expansion, blocking = polynomial(bkd, 2, 3)
    samples_np = uniform(2, 10, 26)
    fitter = LeastInterpolationFitter(bkd, blocking)

    def coefficients(data: Array) -> Array:
        return fitter.fit(expansion, bkd.asarray(samples_np), data).params()[:, 0]

    jac = bkd.jacobian(coefficients, bkd.asarray(normal((10,), 27)))
    inverse = np.linalg.inv(
        bkd.to_numpy(expansion.basis_matrix(bkd.asarray(samples_np)))
    )
    bkd.assert_allclose(jac, bkd.asarray(inverse), rtol=1e-8, atol=1e-9)


class TestLeastInterpolant:
    def test_adding_samples_equals_fitting_all(self, bkd: Backend[Array]) -> None:
        expansion, blocking = polynomial(bkd, 2, 5, nqoi=2)
        samples = bkd.asarray(uniform(2, 18, 28))
        values = bkd.asarray(normal((2, 18), 29))
        interpolant = LeastInterpolant(expansion, blocking)
        for start, stop in [(0, 7), (7, 8), (8, 18)]:
            interpolant.add_samples(samples[:, start:stop], values[:, start:stop])
        assert interpolant.nsamples() == 18
        once = LeastInterpolationFitter(bkd, blocking).fit(expansion, samples, values)
        bkd.assert_allclose(
            interpolant.system().coefficients(interpolant.values()),
            once.params(),
            rtol=1e-8,
            atol=1e-9,
        )

    def test_spaces_are_nested(self, bkd: Backend[Array]) -> None:
        """The second space contains the first, so data taken from the
        first interpolant is reproduced after points are added."""
        expansion, blocking = polynomial(bkd, 2, 6)
        interpolant = LeastInterpolant(expansion, blocking)
        interpolant.add_samples(
            bkd.asarray(uniform(2, 8, 30)), bkd.asarray(normal((1, 8), 31))
        )
        first = interpolant.surrogate()
        more = bkd.asarray(uniform(2, 9, 32))
        interpolant.add_samples(more, first(more))
        test = bkd.asarray(uniform(2, 40, 33))
        bkd.assert_allclose(interpolant.surrogate()(test), first(test), atol=1e-8)

    def test_too_small_an_index_set_leaves_it_unchanged(
        self, bkd: Backend[Array]
    ) -> None:
        expansion, blocking = polynomial(bkd, 2, 2)
        interpolant = LeastInterpolant(expansion, blocking)
        interpolant.add_samples(
            bkd.asarray(uniform(2, 5, 34)), bkd.asarray(normal((1, 5), 35))
        )
        for nnew in (2, 3):
            with pytest.raises(ValueError, match=f"only 6 of {5 + nnew}"):
                interpolant.add_samples(
                    bkd.asarray(uniform(2, nnew, 36)),
                    bkd.asarray(normal((1, nnew), 37)),
                )
            assert interpolant.nsamples() == 5

    def test_extend_basis_before_samples_blocks_by_degree(
        self, bkd: Backend[Array]
    ) -> None:
        small, small_blocks = polynomial(bkd, 2, 2)
        large, large_blocks = polynomial(bkd, 2, 3)
        interpolant = LeastInterpolant(small, small_blocks)
        interpolant.extend_basis(large)
        samples = bkd.asarray(uniform(2, 8, 38))
        values = bkd.asarray(normal((1, 8), 39))
        interpolant.add_samples(samples, values)
        once = LeastInterpolationFitter(bkd, large_blocks).fit(large, samples, values)
        bkd.assert_allclose(
            interpolant.system().coefficients(interpolant.values()),
            once.params(),
            atol=1e-10,
        )

    def test_christoffel_weights_leave_it_after_extend_basis(
        self, bkd: Backend[Array]
    ) -> None:
        """Extending the basis changes the Christoffel weights on every
        row; the interpolant must not change with them."""
        samples = bkd.asarray(uniform(2, 14, 40))
        values = bkd.asarray(normal((1, 14), 41))
        results: List[Array] = []
        for weighting in (None, ChristoffelWeighting(bkd)):
            small, blocks = polynomial(bkd, 2, 2)
            interpolant = LeastInterpolant(small, blocks, weighting=weighting)
            interpolant.add_samples(samples[:, :6], values[:, :6])
            interpolant.extend_basis(polynomial(bkd, 2, 4)[0])
            interpolant.add_samples(samples[:, 6:], values[:, 6:])
            results.append(interpolant.system().coefficients(interpolant.values()))
        bkd.assert_allclose(results[1], results[0], atol=1e-10)

    def test_rejects_bad_input(self, bkd: Backend[Array]) -> None:
        expansion, blocking = polynomial(bkd, 2, 2)
        with pytest.raises(ValueError, match="no samples"):
            LeastInterpolant(expansion, blocking).surrogate()
        with pytest.raises(ValueError, match="columns"):
            LeastInterpolant(polynomial(bkd, 2, 3)[0], blocking)
        interpolant = LeastInterpolant(expansion, blocking)
        interpolant.add_samples(
            bkd.asarray(uniform(2, 3, 42)), bkd.asarray(normal((2, 3), 43))
        )
        with pytest.raises(ValueError, match="2 QoI"):
            interpolant.add_samples(
                bkd.asarray(uniform(2, 1, 44)), bkd.asarray(normal((1, 1), 45))
            )
        with pytest.raises(ValueError, match="fewer than 6"):
            interpolant.extend_basis(polynomial(bkd, 2, 1)[0])
