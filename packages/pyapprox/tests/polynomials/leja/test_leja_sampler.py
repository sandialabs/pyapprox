"""LejaSampler selects candidates (rows of the weighted candidates-by-basis
matrix) as partial pivoting does, and follows changes of weights and of
basis without refactoring.

The reference is the textbook greedy elimination on NumPy copies
(``tests._helpers.linalg.greedy_pivots``).
"""

from typing import Generic

import numpy as np
import pytest
from numpy.typing import NDArray

from pyapprox.linalg.pivoted_lu import PivotedLUFactorizer
from pyapprox.polynomials.leja import ChristoffelWeighting, LejaSampler
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.linalg.greedy_pivots import greedy_pivots


class Monomials(Generic[Array]):
    """Graded monomials in two variables up to total degree ``degree``;
    nested: the basis of degree d leads the basis of degree d + 1."""

    def __init__(self, bkd: Backend[Array], degree: int) -> None:
        self._bkd = bkd
        self._degree = degree

    def __call__(self, samples: Array) -> Array:
        cols = [
            samples[0] ** ii * samples[1] ** (nn - ii)
            for nn in range(self._degree + 1)
            for ii in range(nn, -1, -1)
        ]
        return self._bkd.stack(cols, axis=1)


def monomials_np(samples: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    cols = [
        samples[0] ** ii * samples[1] ** (nn - ii)
        for nn in range(degree + 1)
        for ii in range(nn, -1, -1)
    ]
    result: NDArray[np.float64] = np.stack(cols, axis=1)
    return result


class FirstVariableWeight(Generic[Array]):
    """``1 / (1 + 4 x_1^2)``, a fixed weight."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def __call__(self, samples: Array, basis_values: Array) -> Array:
        return (1.0 / (1.0 + 4.0 * samples[0] ** 2))[:, None]

    def jacobian(
        self, samples: Array, basis_values: Array, basis_jacobians: Array
    ) -> Array:
        raise NotImplementedError


class SecondVariableWeight(FirstVariableWeight[Array]):
    """``1 + 3 x_2^2``, a fixed weight."""

    def __call__(self, samples: Array, basis_values: Array) -> Array:
        return (1.0 + 3.0 * samples[1] ** 2)[:, None]


def as_index(bkd: Backend[Array], indices: list[int]) -> Array:
    return bkd.asarray(indices, dtype=bkd.index_dtype())


class TestLejaSampler:
    @pytest.mark.parametrize("npts", [4, 10])
    def test_selects_greedy_candidates(self, bkd: Backend[Array], npts: int) -> None:
        cand = np.random.default_rng(0).uniform(-1, 1, (2, 200))
        sampler = LejaSampler(bkd, Monomials(bkd, 3), bkd.asarray(cand))
        sampler.sample(npts)
        bkd.assert_allclose(
            sampler.get_selected_indices(),
            as_index(bkd, greedy_pivots(monomials_np(cand, 3), npts)),
        )

    def test_incremental_sampling(self, bkd: Backend[Array]) -> None:
        cand = np.random.default_rng(1).uniform(-1, 1, (2, 150))
        sampler = LejaSampler(bkd, Monomials(bkd, 3), bkd.asarray(cand))
        sampler.sample(3)
        new = sampler.sample_incremental(7)
        assert tuple(new.shape) == (2, 7)
        bkd.assert_allclose(
            sampler.get_selected_indices(),
            as_index(bkd, greedy_pivots(monomials_np(cand, 3), 10)),
        )

    def test_injected_factorizer(self, bkd: Backend[Array]) -> None:
        cand = np.random.default_rng(2).uniform(-1, 1, (2, 80))
        sampler: LejaSampler[Array] = LejaSampler(
            bkd, Monomials(bkd, 2), bkd.asarray(cand), factorizer=PivotedLUFactorizer
        )
        sampler.sample(6)
        assert sampler.success()
        with pytest.raises(TypeError):
            LejaSampler(bkd, Monomials(bkd, 2), bkd.asarray(cand), factorizer=3)  # type: ignore[arg-type]

    @pytest.mark.parametrize("nfirst", [0, 4])
    def test_update_weights_takes_effect(
        self, bkd: Backend[Array], nfirst: int
    ) -> None:
        """After update_weights, later points are those of the new weights
        with the earlier points kept."""
        cand = np.random.default_rng(3).uniform(-1, 1, (2, 150))
        mat = monomials_np(cand, 3)
        w1 = np.sqrt(1.0 / (1.0 + 4.0 * cand[0] ** 2))
        w2 = np.sqrt(1.0 + 3.0 * cand[1] ** 2)
        sampler = LejaSampler(
            bkd,
            Monomials(bkd, 3),
            bkd.asarray(cand),
            weighting=FirstVariableWeight(bkd),
        )
        if nfirst:
            sampler.sample(nfirst)
        sampler.update_weights(SecondVariableWeight(bkd))
        sampler.sample(10)
        first = greedy_pivots(w1[:, None] * mat, nfirst)
        expected = greedy_pivots(w2[:, None] * mat, 10, first)
        bkd.assert_allclose(sampler.get_selected_indices(), as_index(bkd, expected))

    def test_christoffel_grown_with_basis(self, bkd: Backend[Array]) -> None:
        """Select for degree 2 (6 points), extend to degree 4 (the
        Christoffel weights change), continue to 15 points: equals the
        greedy selection under the new weights with the first 6 kept."""
        cand = np.random.default_rng(4).uniform(-1, 1, (2, 300))
        v2, v4 = monomials_np(cand, 2), monomials_np(cand, 4)
        sw2 = np.sqrt(300.0 / np.sum(v2**2, axis=1))
        sw4 = np.sqrt(300.0 / np.sum(v4**2, axis=1))
        first = greedy_pivots(sw2[:, None] * v2, 6)
        expected = greedy_pivots(sw4[:, None] * v4, 15, first)
        sampler = LejaSampler(
            bkd,
            Monomials(bkd, 2),
            bkd.asarray(cand),
            weighting=ChristoffelWeighting(bkd),
        )
        sampler.sample(6)
        sampler.extend_basis(Monomials(bkd, 4))
        sampler.sample(15)
        bkd.assert_allclose(sampler.get_selected_indices(), as_index(bkd, expected))

    def test_extend_basis_must_be_nested(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        cand = bkd.asarray(np.random.default_rng(5).uniform(-1, 1, (2, 50)))
        sampler = LejaSampler(bkd, Monomials(bkd, 2), cand)
        sampler.sample(3)
        with pytest.raises(ValueError):
            sampler.extend_basis(Monomials(bkd, 1))

    def test_rejects_too_many_samples(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        cand = bkd.asarray(np.random.default_rng(6).uniform(-1, 1, (2, 5)))
        sampler = LejaSampler(bkd, Monomials(bkd, 2), cand)
        with pytest.raises(ValueError):
            sampler.sample(6)
