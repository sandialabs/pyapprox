"""A moment compressor with Leja-seeded candidates and the linalg NNLS
solvers: the pieces from polynomials and linalg satisfy the protocols
quadrature owns, and the compressed rule keeps the degree-N Gram matrix
of a tensor Gauss-Legendre rule on [-1, 1]^2 when compressed against the
degree-2N basis, on fewer candidates than the rule has nodes."""

import math
from typing import Tuple

import numpy as np
import pytest

from pyapprox.linalg.nnls import EarlyStoppingLawsonHanson, ScipyNNLS
from pyapprox.multiindex import compute_hyperbolic_indices
from pyapprox.polynomials.leja.candidates import LejaSeededCandidates
from pyapprox.probability import UniformMarginal
from pyapprox.quadrature.compression import (
    CandidateSelectorProtocol,
    MomentCompressor,
    NNLSSolverProtocol,
)
from pyapprox.surrogates.affine.basis import OrthonormalPolynomialBasis
from pyapprox.surrogates.pairing.marginal_bases import create_bases_1d
from pyapprox.util.backends.protocols import Array, Backend


def gauss_square(bkd: Backend[Array], npoints: int) -> Tuple[Array, Array]:
    x, w = np.polynomial.legendre.leggauss(npoints)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    weights = np.outer(w, w).ravel() / 4.0
    return bkd.asarray(np.stack([xx.ravel(), yy.ravel()])), bkd.asarray(weights)


def legendre(bkd: Backend[Array], degree: int) -> OrthonormalPolynomialBasis[Array]:
    marginals = [UniformMarginal(-1.0, 1.0, bkd)] * 2
    indices = compute_hyperbolic_indices(2, degree, 1.0, bkd)
    return OrthonormalPolynomialBasis(create_bases_1d(marginals, bkd), bkd, indices)


def test_protocols_are_satisfied(bkd: Backend[Array]) -> None:
    assert isinstance(LejaSeededCandidates(bkd), CandidateSelectorProtocol)
    assert isinstance(ScipyNNLS(bkd), NNLSSolverProtocol)
    assert isinstance(
        EarlyStoppingLawsonHanson(bkd, relative_tolerance=1e-12), NNLSSolverProtocol
    )


@pytest.mark.parametrize("solver_kind", ["scipy", "early"])
def test_leja_seeded_compression_keeps_the_gram_matrix(
    bkd: Backend[Array], solver_kind: str
) -> None:
    degree = 6
    points, weights = gauss_square(bkd, 30)
    basis = legendre(bkd, 2 * degree)
    solver: NNLSSolverProtocol[Array] = ScipyNNLS(bkd)
    if solver_kind == "early":
        solver = EarlyStoppingLawsonHanson(bkd, relative_tolerance=1e-13)
    compressor = MomentCompressor(
        bkd, solver, selector=LejaSeededCandidates(bkd, oversample=2.0, seed=3)
    )
    (cpoints, cweights), info = compressor.compress(points, weights, basis)
    nterms = math.comb(degree + 2, 2)
    assert info.relative_residual <= 1e-12
    assert bkd.to_bool(bkd.all(cweights > 0.0))
    values = basis(cpoints)[:, :nterms]
    bkd.assert_allclose(
        (values * cweights[:, None]).T @ values, bkd.eye(nterms), atol=1e-11
    )
