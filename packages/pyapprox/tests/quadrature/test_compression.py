"""Compressing a rule to as many positive-weight nodes as moments.

The base rule is a tensor Gauss-Legendre rule for the uniform probability
measure on [-1, 1]^2 (from NumPy, an independent oracle), exact to degree
59, and the basis is the orthonormal Legendre products for that measure,
so the compressed rule's Gram matrix of the degree-N basis is checked
against the identity: compressing against the degree-2N basis must keep
every degree-2N product integrated. The NNLS solver is a test-local
stand-in over SciPy, since quadrature's tests do not import linalg.
"""

import math
from dataclasses import dataclass
from typing import Generic, List, Tuple

import numpy as np
import pytest

from pyapprox.quadrature.compression import (
    AllCandidates,
    CompressionBasisProtocol,
    MomentCompressor,
)
from pyapprox.util.backends.protocols import Array, Backend


class LegendreProducts(Generic[Array]):
    """Legendre products in two variables up to total degree ``degree``,
    orthonormal for the uniform probability measure on [-1, 1]^2."""

    def __init__(self, bkd: Backend[Array], degree: int) -> None:
        self._bkd = bkd
        self._degree = degree
        self._pairs: List[Tuple[int, int]] = [
            (ii, total - ii)
            for total in range(degree + 1)
            for ii in range(total, -1, -1)
        ]

    def _legendre(self, x: Array) -> List[Array]:
        values = [self._bkd.ones(x.shape, dtype=x.dtype), x]
        for nn in range(1, self._degree):
            values.append(
                ((2 * nn + 1) * x * values[nn] - nn * values[nn - 1]) / (nn + 1)
            )
        return [values[nn] * math.sqrt(2 * nn + 1) for nn in range(self._degree + 1)]

    def __call__(self, samples: Array) -> Array:
        px, py = self._legendre(samples[0]), self._legendre(samples[1])
        return self._bkd.stack([px[ii] * py[jj] for ii, jj in self._pairs], axis=1)


@dataclass(frozen=True)
class _Result(Generic[Array]):
    weights: Array
    relative_residual: float


class ScipyStandIn(Generic[Array]):
    """``scipy.optimize.nnls`` to full convergence."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def solve(self, matrix: Array, target: Array) -> _Result[Array]:
        from scipy.optimize import nnls

        bkd = self._bkd
        weights, residual = nnls(bkd.to_numpy(matrix), bkd.to_numpy(target))
        relative = float(residual) / bkd.to_float(bkd.norm(target))
        return _Result(bkd.asarray(weights), relative)


class FirstHalf(Generic[Array]):
    """The first half of the rows."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def select(self, values: Array) -> Array:
        nhalf = int(values.shape[0]) // 2
        return self._bkd.arange(nhalf, dtype=self._bkd.index_dtype())


def gauss_square(bkd: Backend[Array], npoints: int) -> Tuple[Array, Array]:
    """Tensor Gauss-Legendre points (2, npoints^2) and probability weights."""
    x, w = np.polynomial.legendre.leggauss(npoints)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    weights = np.outer(w, w).ravel() / 4.0
    return bkd.asarray(np.stack([xx.ravel(), yy.ravel()])), bkd.asarray(weights)


def gram(
    basis: CompressionBasisProtocol[Array], points: Array, weights: Array, nterms: int
) -> Array:
    values = basis(points)[:, :nterms]
    return (values * weights[:, None]).T @ values


class TestMomentCompressor:
    @pytest.mark.parametrize("degree", [4, 8])
    def test_gram_matrix_is_kept(self, bkd: Backend[Array], degree: int) -> None:
        points, weights = gauss_square(bkd, 30)
        basis = LegendreProducts(bkd, 2 * degree)
        compressor = MomentCompressor(bkd, ScipyStandIn(bkd))
        (cpoints, cweights), info = compressor.compress(points, weights, basis)
        nterms = math.comb(degree + 2, 2)
        assert info.nterms == math.comb(2 * degree + 2, 2)
        assert int(cweights.shape[0]) <= info.nterms
        assert info.relative_residual < 1e-12
        assert bkd.to_bool(bkd.all(cweights > 0.0))
        bkd.assert_allclose(
            gram(basis, cpoints, cweights, nterms), bkd.eye(nterms), atol=1e-11
        )

    def test_kept_points_are_the_rule_points(self, bkd: Backend[Array]) -> None:
        """The compressed points are the base points at the reported
        indices, and the weights are probabilities."""
        points, weights = gauss_square(bkd, 30)
        basis = LegendreProducts(bkd, 8)
        compressor = MomentCompressor(bkd, ScipyStandIn(bkd))
        (cpoints, cweights), info = compressor.compress(points, weights, basis)
        # The weights sum to one only as far as the moments are matched.
        assert info.relative_residual < 1e-12
        bkd.assert_allclose(cpoints, points[:, info.indices])
        bkd.assert_allclose(
            bkd.sum(cweights, keepdims=True), bkd.ones((1,)), rtol=1e-12
        )

    def test_degree_n_moments_do_not_keep_the_gram_matrix(
        self, bkd: Backend[Array]
    ) -> None:
        """Wrong-model control: compressing against the degree-N basis only."""
        degree = 6
        points, weights = gauss_square(bkd, 30)
        basis = LegendreProducts(bkd, degree)
        compressor = MomentCompressor(bkd, ScipyStandIn(bkd))
        (cpoints, cweights), _ = compressor.compress(points, weights, basis)
        nterms = math.comb(degree + 2, 2)
        error = bkd.max(
            bkd.abs(gram(basis, cpoints, cweights, nterms) - bkd.eye(nterms))
        )
        assert bkd.to_float(error) > 1e-3

    def test_injected_selector_limits_the_nodes(self, bkd: Backend[Array]) -> None:
        points, weights = gauss_square(bkd, 10)
        basis = LegendreProducts(bkd, 3)
        compressor = MomentCompressor(bkd, ScipyStandIn(bkd), selector=FirstHalf(bkd))
        _, info = compressor.compress(points, weights, basis)
        assert bkd.to_bool(bkd.all(info.indices < 50))

    def test_all_candidates_is_every_row(self, bkd: Backend[Array]) -> None:
        bkd.assert_allclose(
            AllCandidates(bkd).select(bkd.zeros((7, 3))),
            bkd.arange(7, dtype=bkd.index_dtype()),
        )

    def test_rejects_bad_input(self, bkd: Backend[Array]) -> None:
        points, weights = gauss_square(bkd, 3)
        basis = LegendreProducts(bkd, 1)
        compressor = MomentCompressor(bkd, ScipyStandIn(bkd))
        with pytest.raises(ValueError, match="weights must have shape"):
            compressor.compress(points, weights[:, None], basis)
        with pytest.raises(ValueError, match="points must have shape"):
            compressor.compress(points[0], weights, basis)
        with pytest.raises(TypeError, match="CompressionBasisProtocol"):
            compressor.compress(points, weights, object())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="selector"):
            MomentCompressor(
                bkd,
                ScipyStandIn(bkd),
                selector=object(),  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="solver"):
            MomentCompressor(bkd, object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="chunk"):
            MomentCompressor(bkd, ScipyStandIn(bkd), chunk=0)
