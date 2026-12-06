"""LejaSeededCandidates: the LU pivots of a basis matrix plus random rows."""

import numpy as np
import pytest

from pyapprox.linalg.pivoted_lu import BlockPivotedLU
from pyapprox.polynomials.leja.candidates import LejaSeededCandidates
from pyapprox.util.backends.protocols import Array, Backend


def matrix(bkd: Backend[Array], nrows: int, ncols: int) -> Array:
    rng = np.random.default_rng(3)
    return bkd.asarray(np.vander(rng.uniform(-1.0, 1.0, nrows), ncols))


class TestLejaSeededCandidates:
    def test_holds_the_lu_pivots_and_random_rows(self, bkd: Backend[Array]) -> None:
        values = matrix(bkd, 40, 6)
        selected = LejaSeededCandidates(bkd, oversample=0.5).select(values)
        assert int(selected.shape[0]) == 6 + 3
        assert bkd.to_bool(bkd.all(selected[1:] > selected[:-1]))
        lu = BlockPivotedLU(bkd, values, atol=0.0, rtol=0.0)
        lu.factorize(6)
        chosen = set(int(ii) for ii in bkd.to_numpy(selected))
        assert set(int(ii) for ii in bkd.to_numpy(lu.pivots())) <= chosen

    def test_random_rows_are_capped_by_the_rows_left(self, bkd: Backend[Array]) -> None:
        selected = LejaSeededCandidates(bkd, oversample=4.0).select(matrix(bkd, 8, 5))
        bkd.assert_allclose(selected, bkd.arange(8, dtype=bkd.index_dtype()))

    def test_seed_fixes_the_random_rows(self, bkd: Backend[Array]) -> None:
        values = matrix(bkd, 40, 6)
        first = LejaSeededCandidates(bkd, seed=5).select(values)
        bkd.assert_allclose(LejaSeededCandidates(bkd, seed=5).select(values), first)

    def test_rejects_negative_oversample(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError, match="oversample"):
            LejaSeededCandidates(bkd, oversample=-1.0)
