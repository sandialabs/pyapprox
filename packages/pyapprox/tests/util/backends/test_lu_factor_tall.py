"""``bkd.lu_factor`` on tall (m > n) matrices, the contract the pivoted LU
factorizer relies on: pivots of partial pivoting, ``P A = L U``, and the
first ``k`` pivots depending only on the first ``k`` columns."""

import numpy as np

from pyapprox.util.backends.protocols import Array, Backend


def _row_order(bkd: Backend[Array], swaps: Array, nrows: int) -> Array:
    order = list(range(nrows))
    for ii in range(int(swaps.shape[0])):
        jj = bkd.to_int(swaps[ii])
        order[ii], order[jj] = order[jj], order[ii]
    return bkd.asarray(order, dtype=bkd.index_dtype())


class TestTallLUFactor:
    def test_factors_reconstruct(self, bkd: Backend[Array]) -> None:
        rng = np.random.default_rng(0)
        matrix = bkd.asarray(
            rng.standard_normal((60, 12)) * np.exp(-0.3 * np.arange(12))[None, :]
        )
        lu, swaps = bkd.lu_factor(matrix)
        assert tuple(lu.shape) == (60, 12)
        assert tuple(swaps.shape) == (12,)
        lower = bkd.tril(lu, k=-1) + bkd.eye(60, 12)
        upper = bkd.triu(lu[:12])
        bkd.assert_allclose(lower @ upper, matrix[_row_order(bkd, swaps, 60)])

    def test_first_pivots_from_leading_columns(self, bkd: Backend[Array]) -> None:
        rng = np.random.default_rng(1)
        matrix = bkd.asarray(rng.standard_normal((40, 10)))
        _, full = bkd.lu_factor(matrix)
        _, lead = bkd.lu_factor(matrix[:, :4])
        bkd.assert_allclose(full[:4], lead)

    def test_first_pivot_is_largest_entry(self, bkd: Backend[Array]) -> None:
        rng = np.random.default_rng(2)
        matrix = bkd.asarray(rng.standard_normal((30, 5)))
        _, swaps = bkd.lu_factor(matrix)
        bkd.assert_allclose(swaps[:1], bkd.argmax(bkd.abs(matrix[:, 0]))[None])
