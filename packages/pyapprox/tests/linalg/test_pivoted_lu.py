"""BlockPivotedLU against a plain greedy elimination.

The reference is the textbook algorithm, one rank-1 update per pivot on
NumPy copies: at step ``j`` take the row with the largest remaining entry
of column ``j`` (or the next forced row), so it shares nothing with the
blocked, left-looking implementation under test but the pivot rule.
"""

from typing import Generic, List, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray

from pyapprox.linalg.pivoted_lu import (
    BlockPivotedLU,
    BlockPivotRuleProtocol,
    BlockPivots,
    ColumnBlockOperatorProtocol,
    DenseColumnBlockOperator,
    ExtendableColumnOperatorProtocol,
    ForcedRows,
    PartialPivoting,
    RowScalableColumnOperatorProtocol,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.linalg.greedy_pivots import graded, greedy_pivots


def check_factors(
    bkd: Backend[Array], factorizer: BlockPivotedLU[Array], matrix: Array
) -> None:
    lower, upper = factorizer.factors()
    k = factorizer.npivots()
    bkd.assert_allclose(lower @ upper, matrix[factorizer.pivots()][:, :k], atol=1e-10)


class TestBlockPivotedLU:
    @pytest.mark.parametrize("npivots", [1, 9, 25])
    def test_matches_greedy_elimination(
        self, bkd: Backend[Array], npivots: int
    ) -> None:
        matrix = graded(120, 25, 0)
        factorizer = BlockPivotedLU(bkd, bkd.asarray(matrix))
        factorizer.factorize(npivots)
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, npivots), dtype=bkd.index_dtype()),
        )
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    def test_update_continues(self, bkd: Backend[Array]) -> None:
        matrix = graded(120, 25, 1)
        factorizer = BlockPivotedLU(bkd, bkd.asarray(matrix))
        factorizer.factorize(6)
        factorizer.update(13)
        factorizer.update(25)
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 25), dtype=bkd.index_dtype()),
        )
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    def test_add_columns_then_update(self, bkd: Backend[Array]) -> None:
        matrix = graded(120, 25, 2)
        factorizer = BlockPivotedLU(bkd, bkd.asarray(matrix[:, :10]))
        factorizer.factorize(10)
        factorizer.add_columns(bkd.asarray(matrix[:, 10:]))
        factorizer.update(25)
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 25), dtype=bkd.index_dtype()),
        )
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    def test_add_rows_then_update(self, bkd: Backend[Array]) -> None:
        matrix = graded(150, 25, 3)
        factorizer = BlockPivotedLU(bkd, bkd.asarray(matrix[:100]))
        factorizer.factorize(8)
        first = greedy_pivots(matrix[:100], 8)
        factorizer.add_rows(bkd.asarray(matrix[100:]))
        factorizer.update(25)
        # Rows added after 8 pivots compete only for the later pivots.
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 25, first), dtype=bkd.index_dtype()),
        )
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    @pytest.mark.parametrize("nforced", [3, 33, 70])
    def test_init_pivots(self, bkd: Backend[Array], nforced: int) -> None:
        """33 and 70 forced rows exceed one leaf of the recursive block."""
        matrix = graded(300, 90, 4)
        rng = np.random.default_rng(5)
        forced = [int(ii) for ii in rng.choice(300, nforced, replace=False)]
        factorizer = BlockPivotedLU(
            bkd,
            bkd.asarray(matrix),
            init_pivots=bkd.asarray(forced, dtype=bkd.index_dtype()),
        )
        factorizer.factorize(90)
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 90, forced), dtype=bkd.index_dtype()),
        )
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    def test_small_pivot_stops(self, bkd: Backend[Array]) -> None:
        matrix = graded(40, 6, 6)
        matrix[:, 4] = matrix[:, 0] + matrix[:, 1]  # rank deficient at column 4
        factorizer = BlockPivotedLU(bkd, bkd.asarray(matrix), rtol=1e-10)
        factorizer.factorize(6)
        assert not factorizer.success()
        assert factorizer.npivots() == 4

    def test_forced_small_pivot_stops(self, bkd: Backend[Array]) -> None:
        matrix = graded(60, 40, 7)
        matrix[7] = 1e-17 * matrix[7]  # a forced row that is numerically zero
        forced = [3, 9, 20, 7, 30]
        factorizer = BlockPivotedLU(
            bkd,
            bkd.asarray(matrix),
            rtol=1e-12,
            init_pivots=bkd.asarray(forced, dtype=bkd.index_dtype()),
        )
        factorizer.factorize(10)
        assert not factorizer.success()
        bkd.assert_allclose(
            factorizer.pivots(), bkd.asarray([3, 9, 20], dtype=bkd.index_dtype())
        )

    @pytest.mark.parametrize("k", [0, 3, 8])
    def test_rescale_rows_matches_refactoring(
        self, bkd: Backend[Array], k: int
    ) -> None:
        """Rescaling after k pivots then continuing equals factorizing the
        rescaled matrix with those k pivots forced."""
        rng = np.random.default_rng(8)
        matrix = graded(60, 12, 8)
        scale = rng.uniform(0.3, 3.0, 60)
        factorizer = BlockPivotedLU(bkd, bkd.asarray(matrix))
        factorizer.factorize(k)
        first = greedy_pivots(matrix, k)
        factorizer.rescale_rows(bkd.asarray(scale))
        factorizer.update(12)
        expected = greedy_pivots(scale[:, None] * matrix, 12, first)
        bkd.assert_allclose(
            factorizer.pivots(), bkd.asarray(expected, dtype=bkd.index_dtype())
        )
        check_factors(bkd, factorizer, bkd.asarray(scale[:, None] * matrix))

    def test_rescale_rows_rejects_wrong_shape(self, bkd: Backend[Array]) -> None:
        factorizer = BlockPivotedLU(bkd, bkd.asarray(graded(10, 3, 9)))
        with pytest.raises(ValueError):
            factorizer.rescale_rows(bkd.ones((10, 1)))

    def test_default_tolerance_is_scale_free(self, bkd: Backend[Array]) -> None:
        """A matrix scaled by 1e-20 factors fully under the default relative
        test; an absolute 1e-14 stops it at the first pivot."""
        matrix = 1e-20 * graded(50, 8, 18)
        relative = BlockPivotedLU(bkd, bkd.asarray(matrix))
        relative.factorize(8)
        assert relative.success()
        bkd.assert_allclose(
            relative.pivots(),
            bkd.asarray(greedy_pivots(matrix, 8), dtype=bkd.index_dtype()),
        )
        absolute = BlockPivotedLU(bkd, bkd.asarray(matrix), atol=1e-14, rtol=0.0)
        absolute.factorize(8)
        assert not absolute.success()
        assert absolute.npivots() == 0

    def test_stop_does_not_depend_on_panel_split(self, bkd: Backend[Array]) -> None:
        """The rtol reference is the largest pivot so far, carried across
        calls: one panel and three give the same stop."""
        matrix = graded(40, 8, 19)
        matrix[:, 5] = matrix[:, 0] - 2.0 * matrix[:, 2]  # deficient at column 5
        whole = BlockPivotedLU(bkd, bkd.asarray(matrix), rtol=1e-10)
        whole.factorize(8)
        steps = BlockPivotedLU(bkd, bkd.asarray(matrix), rtol=1e-10)
        steps.factorize(2)
        steps.update(4)
        steps.update(8)
        assert not whole.success() and not steps.success()
        assert whole.npivots() == steps.npivots() == 5
        bkd.assert_allclose(steps.pivots(), whole.pivots())

    def test_rejects_negative_tolerances(self, bkd: Backend[Array]) -> None:
        matrix = bkd.asarray(graded(10, 3, 20))
        with pytest.raises(ValueError):
            BlockPivotedLU(bkd, matrix, atol=-1.0)
        with pytest.raises(ValueError):
            BlockPivotedLU(bkd, matrix, rtol=-1e-14)

    @pytest.mark.parametrize("bad", [[[1, 2]], [1, 4, 1], [0, 10], [-1, 3]], ids=str)
    def test_rejects_bad_init_pivots(
        self, bkd: Backend[Array], bad: list[int] | list[list[int]]
    ) -> None:
        """2D, a repeated row, a row past the end, a negative row."""
        matrix = bkd.asarray(graded(10, 3, 21))
        init = bkd.asarray(bad, dtype=bkd.index_dtype())
        with pytest.raises(ValueError):
            BlockPivotedLU(bkd, matrix, init_pivots=init)
        factorizer = BlockPivotedLU(bkd, matrix)
        with pytest.raises(ValueError):
            factorizer.factorize(3, init_pivots=init)


class LazyColumns(Generic[Array]):
    """Columns evaluated on demand; records the largest column read."""

    def __init__(self, matrix: NDArray[np.float64], bkd: Backend[Array]) -> None:
        self._matrix = matrix
        self._bkd = bkd
        self.max_read = 0

    def nrows(self) -> int:
        return int(self._matrix.shape[0])

    def ncols(self) -> int:
        return int(self._matrix.shape[1])

    def columns(self, start: int, stop: int) -> Array:
        self.max_read = max(self.max_read, stop)
        return self._bkd.asarray(self._matrix[:, start:stop])


class TestColumnOperators:
    def test_reads_only_needed_columns(self, bkd: Backend[Array]) -> None:
        matrix = graded(120, 25, 10)
        operator = LazyColumns(matrix, bkd)
        assert isinstance(operator, ColumnBlockOperatorProtocol)
        factorizer = BlockPivotedLU(bkd, operator)
        factorizer.factorize(5)
        factorizer.update(9)
        assert operator.max_read == 9
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 9), dtype=bkd.index_dtype()),
        )

    def test_rescaled_operator(self, bkd: Backend[Array]) -> None:
        matrix = graded(80, 10, 11)
        scale = np.random.default_rng(12).uniform(0.5, 2.0, 80)
        factorizer = BlockPivotedLU(bkd, LazyColumns(matrix, bkd))
        factorizer.factorize(4)
        first = greedy_pivots(matrix, 4)
        factorizer.rescale_rows(bkd.asarray(scale))
        factorizer.update(10)
        expected = greedy_pivots(scale[:, None] * matrix, 10, first)
        bkd.assert_allclose(
            factorizer.pivots(), bkd.asarray(expected, dtype=bkd.index_dtype())
        )

    def test_operator_cannot_be_extended(self, bkd: Backend[Array]) -> None:
        dense = DenseColumnBlockOperator(bkd.asarray(graded(30, 5, 13)), bkd)
        assert isinstance(dense, ExtendableColumnOperatorProtocol)
        assert isinstance(dense, RowScalableColumnOperatorProtocol)
        factorizer = BlockPivotedLU(bkd, LazyColumns(graded(30, 5, 13), bkd))
        with pytest.raises(TypeError, match="ExtendableColumnOperatorProtocol"):
            factorizer.add_rows(bkd.asarray(graded(2, 5, 14)))
        with pytest.raises(TypeError, match="ExtendableColumnOperatorProtocol"):
            factorizer.add_columns(bkd.asarray(graded(30, 1, 14)))

    def test_dense_operator_shape_checks(self, bkd: Backend[Array]) -> None:
        with pytest.raises(ValueError):
            DenseColumnBlockOperator(bkd.ones((3,)), bkd)
        factorizer = BlockPivotedLU(bkd, bkd.asarray(graded(10, 4, 15)))
        with pytest.raises(ValueError):
            factorizer.add_columns(bkd.ones((9, 1)))
        with pytest.raises(ValueError):
            factorizer.add_rows(bkd.ones((1, 3)))


class RecordingRule(Generic[Array]):
    """Partial pivoting that records (nrows, width, nforced) of each call."""

    def __init__(self, bkd: Backend[Array]) -> None:
        self._rule = PartialPivoting(bkd)
        self.calls: List[Tuple[int, int, int]] = []

    def factor(self, panel: Array, nforced: int) -> BlockPivots[Array]:
        self.calls.append((int(panel.shape[0]), int(panel.shape[1]), nforced))
        return self._rule.factor(panel, nforced)


class TestPivotRules:
    def test_one_call_per_panel(self, bkd: Backend[Array]) -> None:
        """Forced rows are one panel, then each update one more; the
        injected rule gives the default rule's pivots."""
        matrix = graded(120, 25, 22)
        forced = [5, 17, 40]
        init = bkd.asarray(forced, dtype=bkd.index_dtype())
        rule = RecordingRule(bkd)
        assert isinstance(rule, BlockPivotRuleProtocol)
        factorizer = BlockPivotedLU(
            bkd, bkd.asarray(matrix), init_pivots=init, pivot_rule=rule
        )
        factorizer.factorize(6)
        factorizer.update(13)
        assert rule.calls == [(120, 3, 3), (117, 3, 0), (114, 7, 0)]
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 13, forced), dtype=bkd.index_dtype()),
        )
        default = BlockPivotedLU(bkd, bkd.asarray(matrix), init_pivots=init)
        default.factorize(13)
        bkd.assert_allclose(factorizer.pivots(), default.pivots())
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    def test_rejects_non_protocol_rule(self, bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="BlockPivotRuleProtocol"):
            BlockPivotedLU(
                bkd,
                bkd.asarray(graded(10, 3, 23)),
                pivot_rule=object(),  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("nforced", [2, 5])
    def test_blocks_with_forced_rows_match_greedy(
        self, bkd: Backend[Array], nforced: int
    ) -> None:
        """Partial pivoting on column blocks: a block holding forced and
        free rows (a mixed panel) gives the greedy pivots, and blocks do
        not change them."""
        matrix = graded(80, 12, 24)
        forced = [
            int(ii) for ii in np.random.default_rng(26).choice(80, nforced, False)
        ]
        factorizer = BlockPivotedLU(
            bkd,
            bkd.asarray(matrix),
            init_pivots=bkd.asarray(forced, dtype=bkd.index_dtype()),
            pivot_rule=PartialPivoting(bkd),
            block_widths=[4, 4, 4],
        )
        factorizer.factorize(12)
        assert factorizer.success()
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 12, forced), dtype=bkd.index_dtype()),
        )
        check_factors(bkd, factorizer, bkd.asarray(matrix))

    def test_forced_rows_rule_keeps_row_order(self, bkd: Backend[Array]) -> None:
        """Injected for every panel, ForcedRows is LU without pivoting."""
        matrix = graded(40, 6, 25)
        factorizer = BlockPivotedLU(
            bkd, bkd.asarray(matrix), pivot_rule=ForcedRows(bkd)
        )
        factorizer.factorize(2)
        factorizer.update(6)
        bkd.assert_allclose(factorizer.pivots(), bkd.arange(6, dtype=bkd.index_dtype()))
        check_factors(bkd, factorizer, bkd.asarray(matrix))


def test_autodiff_through_factors(autodiff_bkd: AutodiffBackend[Array]) -> None:
    """The factors are differentiable in the matrix entries (pivots fixed)."""
    bkd = autodiff_bkd
    base = graded(12, 4, 16)
    direction = np.random.default_rng(17).standard_normal((12, 4))

    def upper_diag(t: Array) -> Array:
        matrix = bkd.asarray(base) + t[0] * bkd.asarray(direction)
        factorizer = BlockPivotedLU(bkd, matrix)
        _, upper = factorizer.factorize(4)
        return bkd.diag(upper)

    t0 = bkd.zeros((1,))
    jac = bkd.jacobian(upper_diag, t0)
    eps = 1e-6
    fd = (upper_diag(t0 + eps) - upper_diag(t0 - eps)) / (2 * eps)
    bkd.assert_allclose(jac[:, 0], fd, rtol=1e-6, atol=1e-8)
