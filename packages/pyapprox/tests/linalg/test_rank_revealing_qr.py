"""BlockPivotedLU on column blocks with the RankRevealingQR rule.

The reference (``qr_block_pivots``) reduces each block by a dense Schur
complement and orders the rows by LAPACK's column-pivoted QR, so it shares
nothing with the implementation under test but the rule. The identity
checked is ``matrix[pivots] @ H.T == L @ U``, which is ``P V = L U H``
when every block is full.
"""

from typing import List

import numpy as np
import pytest
from numpy.typing import NDArray

from pyapprox.linalg.pivoted_lu import (
    BlockPivotedLU,
    BlockPivotRuleProtocol,
    PartialPivoting,
    RankRevealingQR,
)
from pyapprox.util.backends.autodiff import AutodiffBackend
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.linalg.greedy_pivots import graded, greedy_pivots, qr_block_pivots


def qr_factorizer(
    bkd: Backend[Array],
    matrix: NDArray[np.float64],
    widths: List[int],
    forced: List[int] | None = None,
    rtol: float = 1e-14,
) -> BlockPivotedLU[Array]:
    init = None if forced is None else bkd.asarray(forced, dtype=bkd.index_dtype())
    return BlockPivotedLU(
        bkd,
        bkd.asarray(matrix),
        rtol=rtol,
        init_pivots=init,
        pivot_rule=RankRevealingQR(bkd),
        block_widths=widths,
    )


def check_identity(
    bkd: Backend[Array], factorizer: BlockPivotedLU[Array], matrix: Array
) -> None:
    """``matrix[pivots][:, :c] @ H.T == L @ U`` and ``H`` has orthonormal
    rows."""
    lower, upper = factorizer.factors()
    hmat = factorizer.rotation()
    k, ncols = int(hmat.shape[0]), int(hmat.shape[1])
    bkd.assert_allclose(
        matrix[factorizer.pivots()][:, :ncols] @ hmat.T, lower @ upper, atol=1e-10
    )
    bkd.assert_allclose(hmat @ hmat.T, bkd.eye(k), atol=1e-12)


def block_mask(rows: List[int], cols: List[int]) -> NDArray[np.float64]:
    """1 inside the diagonal blocks of the given row and column widths."""
    mask = np.zeros((sum(rows), sum(cols)))
    r0 = c0 = 0
    for nr, nc in zip(rows, cols):
        mask[r0 : r0 + nr, c0 : c0 + nc] = 1.0
        r0, c0 = r0 + nr, c0 + nc
    return mask


class TestRankRevealingQR:
    def test_satisfies_protocol(self, bkd: Backend[Array]) -> None:
        assert isinstance(RankRevealingQR(bkd), BlockPivotRuleProtocol)

    def test_one_column_blocks_are_partial_pivoting(self, bkd: Backend[Array]) -> None:
        """Leja as the special case: one-column blocks pick the largest
        remaining entry of each column."""
        matrix = graded(120, 25, 30)
        factorizer = qr_factorizer(bkd, matrix, [1] * 25)
        factorizer.factorize(25)
        assert factorizer.success()
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 25), dtype=bkd.index_dtype()),
        )
        check_identity(bkd, factorizer, bkd.asarray(matrix))

    @pytest.mark.parametrize(
        "widths, npivots",
        [([10], 10), ([3, 4, 3], 10), ([1, 2, 3, 4], 10), ([3, 4, 3], 5)],
        ids=str,
    )
    def test_matches_lapack_column_pivoted_qr(
        self, bkd: Backend[Array], widths: List[int], npivots: int
    ) -> None:
        """5 pivots end mid-way through the second block: the greedy QR
        truncated."""
        matrix = np.random.default_rng(31).standard_normal((60, 10))
        expected, hmat = qr_block_pivots(matrix, widths, npivots)
        factorizer = qr_factorizer(bkd, matrix, widths)
        factorizer.factorize(npivots)
        assert factorizer.success()
        bkd.assert_allclose(
            factorizer.pivots(), bkd.asarray(expected, dtype=bkd.index_dtype())
        )
        # The block rows of H agree up to an orthogonal change within each
        # block: compare the projectors.
        computed = factorizer.rotation()
        bkd.assert_allclose(
            computed.T @ computed, bkd.asarray(hmat.T @ hmat), atol=1e-10
        )
        check_identity(bkd, factorizer, bkd.asarray(matrix))

    def test_full_blocks_give_block_orthogonal_h(self, bkd: Backend[Array]) -> None:
        """With every block full, P V = L U H and H is block diagonal and
        orthogonal."""
        widths = [1, 2, 3, 4]
        matrix = graded(50, 10, 32)
        factorizer = qr_factorizer(bkd, matrix, widths)
        lower, upper = factorizer.factorize(10)
        hmat = factorizer.rotation()
        mask = bkd.asarray(block_mask(widths, widths))
        bkd.assert_allclose(hmat * (1.0 - mask), bkd.zeros((10, 10)), atol=0.0)
        bkd.assert_allclose(hmat.T @ hmat, bkd.eye(10), atol=1e-12)
        bkd.assert_allclose(
            bkd.asarray(matrix)[factorizer.pivots()], lower @ upper @ hmat, atol=1e-10
        )

    def test_rank_deficient_block_is_skipped_in_part(self, bkd: Backend[Array]) -> None:
        """A block of rank 2 of width 3 takes 2 pivots and the next block
        continues; partial pivoting on the same blocks stops instead."""
        matrix = graded(50, 9, 33)
        matrix[:, 4] = matrix[:, 2] - 0.5 * matrix[:, 3]
        widths = [2, 3, 4]
        factorizer = qr_factorizer(bkd, matrix, widths, rtol=1e-10)
        factorizer.factorize(9)
        assert not factorizer.success()
        assert "columns exhausted" in factorizer.termination_message()
        assert factorizer.npivots() == 8
        hmat = factorizer.rotation()
        assert tuple(hmat.shape) == (8, 9)
        mask = bkd.asarray(block_mask([2, 2, 4], widths))
        bkd.assert_allclose(hmat * (1.0 - mask), bkd.zeros((8, 9)), atol=0.0)
        check_identity(bkd, factorizer, bkd.asarray(matrix))
        complete = qr_factorizer(bkd, matrix, widths, rtol=1e-10)
        complete.factorize(8)
        assert complete.success()
        bkd.assert_allclose(complete.pivots(), factorizer.pivots())
        lu = BlockPivotedLU(
            bkd,
            bkd.asarray(matrix),
            rtol=1e-10,
            pivot_rule=PartialPivoting(bkd),
            block_widths=widths,
        )
        lu.factorize(9)
        assert not lu.success() and lu.npivots() == 4

    def test_forced_rows_come_first_in_any_order(self, bkd: Backend[Array]) -> None:
        """Forcing two rows in either order spans the same directions and
        leaves the later pivots unchanged."""
        matrix = graded(40, 6, 34)
        widths = [3, 3]
        partial = []
        for forced in ([7, 21], [21, 7]):
            factorizer = qr_factorizer(bkd, matrix, widths, forced)
            factorizer.factorize(2)
            hmat = factorizer.rotation()
            partial.append(hmat.T @ hmat)
            whole = qr_factorizer(bkd, matrix, widths, forced)
            whole.factorize(6)
            assert whole.success()
            bkd.assert_allclose(
                whole.pivots()[:2], bkd.asarray(forced, dtype=bkd.index_dtype())
            )
            check_identity(bkd, whole, bkd.asarray(matrix))
            if forced[0] == 7:
                first = whole.pivots()
        bkd.assert_allclose(partial[0], partial[1], atol=1e-12)
        bkd.assert_allclose(whole.pivots()[2:], first[2:])

    def test_forced_row_in_span_stops(self, bkd: Backend[Array]) -> None:
        """A forced row with no residual in its block stops the
        factorization."""
        matrix = graded(30, 4, 35)
        matrix[9, :2] = 2.0 * matrix[3, :2]
        factorizer = qr_factorizer(bkd, matrix, [2, 2], [3, 9], rtol=1e-10)
        factorizer.factorize(4)
        assert not factorizer.success()
        bkd.assert_allclose(
            factorizer.pivots(), bkd.asarray([3], dtype=bkd.index_dtype())
        )

    def test_update_after_full_block_matches_one_call(
        self, bkd: Backend[Array]
    ) -> None:
        matrix = graded(60, 9, 36)
        steps = qr_factorizer(bkd, matrix, [3, 3, 3])
        steps.factorize(3)
        steps.update(9)
        once = qr_factorizer(bkd, matrix, [3, 3, 3])
        once.factorize(9)
        bkd.assert_allclose(steps.pivots(), once.pivots())
        check_identity(bkd, steps, bkd.asarray(matrix))

    @pytest.mark.parametrize(
        "steps", [[5, 6], [4, 5, 7, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], ids=str
    )
    def test_resume_mid_block_matches_one_call(
        self, bkd: Backend[Array], steps: List[int]
    ) -> None:
        """Stopping inside a block and going on gives the one-call rows and
        H: 5 then 6 equals 6 at once."""
        matrix = np.random.default_rng(37).standard_normal((60, 10))
        widths = [3, 4, 3]
        factorizer = qr_factorizer(bkd, matrix, widths)
        factorizer.factorize(steps[0])
        for npivots in steps[1:]:
            factorizer.update(npivots)
            once = qr_factorizer(bkd, matrix, widths)
            once.factorize(npivots)
            assert factorizer.success()
            bkd.assert_allclose(factorizer.pivots(), once.pivots())
            computed, expected = factorizer.rotation(), once.rotation()
            bkd.assert_allclose(computed, expected, atol=1e-10)
            check_identity(bkd, factorizer, bkd.asarray(matrix))

    def test_update_to_fewer_pivots_keeps_them(self, bkd: Backend[Array]) -> None:
        factorizer = qr_factorizer(bkd, graded(60, 6, 43), [3, 3])
        factorizer.factorize(4)
        before = factorizer.pivots()
        factorizer.update(2)
        bkd.assert_allclose(factorizer.pivots(), before)

    def test_candidates_added_mid_block(self, bkd: Backend[Array]) -> None:
        """Rows added inside an open block join its candidates: the same as
        factoring with them from the start, the chosen rows forced."""
        matrix = np.random.default_rng(44).standard_normal((80, 10))
        widths = [3, 4, 3]
        factorizer = qr_factorizer(bkd, matrix[:50], widths)
        factorizer.factorize(5)
        chosen = [int(ii) for ii in bkd.to_numpy(factorizer.pivots())]
        factorizer.add_rows(bkd.asarray(matrix[50:]))
        factorizer.update(10)
        reference = qr_factorizer(bkd, matrix, widths, chosen)
        reference.factorize(10)
        bkd.assert_allclose(factorizer.pivots(), reference.pivots())
        bkd.assert_allclose(
            factorizer.pivots()[:5], bkd.asarray(chosen, dtype=bkd.index_dtype())
        )
        check_identity(bkd, factorizer, bkd.asarray(matrix))

    def test_rescale_then_resume(self, bkd: Backend[Array]) -> None:
        """Rescaling rows inside an open block keeps the chosen rows and the
        identity; resuming equals factoring the rescaled matrix with them
        forced."""
        matrix = np.random.default_rng(45).standard_normal((60, 10))
        scale = np.random.default_rng(46).uniform(0.3, 3.0, 60)
        scaled = bkd.asarray(scale[:, None] * matrix)
        widths = [3, 4, 3]
        factorizer = qr_factorizer(bkd, matrix, widths)
        factorizer.factorize(5)
        chosen = [int(ii) for ii in bkd.to_numpy(factorizer.pivots())]
        factorizer.rescale_rows(bkd.asarray(scale))
        check_identity(bkd, factorizer, scaled)
        factorizer.update(10)
        reference = qr_factorizer(bkd, scale[:, None] * matrix, widths, chosen)
        reference.factorize(10)
        bkd.assert_allclose(factorizer.pivots(), reference.pivots())
        check_identity(bkd, factorizer, scaled)

    @pytest.mark.parametrize("npivots", [5, 7])
    def test_extending_the_last_block_keeps_its_rows(
        self, bkd: Backend[Array], npivots: int
    ) -> None:
        """Columns appended to the last block, open (5 pivots) or full (7),
        refactor it with its rows first: the same rows, an H over the wider
        block, and then the factorization of the wider blocks with those
        rows forced."""
        matrix = np.random.default_rng(47).standard_normal((60, 10))
        factorizer = qr_factorizer(bkd, matrix[:, :7], [3, 4])
        factorizer.factorize(npivots)
        chosen = [int(ii) for ii in bkd.to_numpy(factorizer.pivots())]
        factorizer.add_columns(bkd.asarray(matrix[:, 7:]), new_block=False)
        factorizer.update(npivots)
        bkd.assert_allclose(
            factorizer.pivots(), bkd.asarray(chosen, dtype=bkd.index_dtype())
        )
        assert tuple(factorizer.rotation().shape) == (npivots, 10)
        check_identity(bkd, factorizer, bkd.asarray(matrix))
        factorizer.update(10)
        reference = qr_factorizer(bkd, matrix, [3, 7], chosen)
        reference.factorize(10)
        bkd.assert_allclose(factorizer.pivots(), reference.pivots())
        check_identity(bkd, factorizer, bkd.asarray(matrix))

    def test_extending_a_partial_pivoting_block(self, bkd: Backend[Array]) -> None:
        matrix = graded(60, 12, 48)
        factorizer = BlockPivotedLU(
            bkd,
            bkd.asarray(matrix[:, :8]),
            pivot_rule=PartialPivoting(bkd),
            block_widths=[4, 4],
        )
        factorizer.factorize(8)
        factorizer.add_columns(bkd.asarray(matrix[:, 8:]), new_block=False)
        factorizer.update(12)
        assert factorizer.success()
        bkd.assert_allclose(
            factorizer.pivots(),
            bkd.asarray(greedy_pivots(matrix, 12), dtype=bkd.index_dtype()),
        )

    def test_extending_needs_blocks(self, bkd: Backend[Array]) -> None:
        factorizer = BlockPivotedLU(bkd, bkd.asarray(graded(20, 4, 49)))
        with pytest.raises(ValueError, match="new_block=False"):
            factorizer.add_columns(bkd.ones((20, 1)), new_block=False)

    def test_restart_forgets_reopened_rows(self, bkd: Backend[Array]) -> None:
        """factorize after a resume forces only init_pivots again."""
        matrix = np.random.default_rng(50).standard_normal((60, 10))
        factorizer = qr_factorizer(bkd, matrix, [3, 4, 3])
        factorizer.factorize(5)
        factorizer.rescale_rows(bkd.asarray(np.linspace(0.5, 2.0, 60)))
        factorizer.update(6)
        factorizer.factorize(6)
        once = qr_factorizer(bkd, matrix, [3, 4, 3])
        once.rescale_rows(bkd.asarray(np.linspace(0.5, 2.0, 60)))
        once.factorize(6)
        bkd.assert_allclose(factorizer.pivots(), once.pivots())

    def test_add_columns_appends_a_block(self, bkd: Backend[Array]) -> None:
        matrix = graded(60, 9, 38)
        factorizer = qr_factorizer(bkd, matrix[:, :6], [3, 3])
        factorizer.factorize(6)
        factorizer.add_columns(bkd.asarray(matrix[:, 6:]))
        factorizer.update(9)
        once = qr_factorizer(bkd, matrix, [3, 3, 3])
        once.factorize(9)
        bkd.assert_allclose(factorizer.pivots(), once.pivots())
        check_identity(bkd, factorizer, bkd.asarray(matrix))

    def test_add_rows_projects_through_h(self, bkd: Backend[Array]) -> None:
        """Rows added after the first block compete for the later blocks
        as if present from the start with the first block's rows forced."""
        matrix = graded(60, 6, 39)
        factorizer = qr_factorizer(bkd, matrix[:40], [2, 2, 2])
        factorizer.factorize(2)
        first = [int(ii) for ii in bkd.to_numpy(factorizer.pivots())]
        factorizer.add_rows(bkd.asarray(matrix[40:]))
        factorizer.update(6)
        reference = qr_factorizer(bkd, matrix, [2, 2, 2], first)
        reference.factorize(6)
        bkd.assert_allclose(factorizer.pivots(), reference.pivots())
        check_identity(bkd, factorizer, bkd.asarray(matrix))

    def test_rejects_bad_blocks(self, bkd: Backend[Array]) -> None:
        matrix = bkd.asarray(graded(20, 6, 40))
        with pytest.raises(ValueError, match="block_widths"):
            BlockPivotedLU(bkd, matrix, block_widths=[3, 2])
        with pytest.raises(ValueError, match="block_widths"):
            BlockPivotedLU(bkd, matrix, block_widths=[3, 0, 3])
        unblocked = BlockPivotedLU(bkd, matrix, pivot_rule=RankRevealingQR(bkd))
        with pytest.raises(ValueError, match="pass block_widths"):
            unblocked.factorize(3)


def test_autodiff_through_factors(autodiff_bkd: AutodiffBackend[Array]) -> None:
    """L, U and H are differentiable in the matrix entries (pivots fixed)."""
    bkd = autodiff_bkd
    base = graded(12, 4, 41)
    direction = np.random.default_rng(42).standard_normal((12, 4))

    def factors(t: Array) -> Array:
        matrix = bkd.asarray(base) + t[0] * bkd.asarray(direction)
        factorizer = BlockPivotedLU(
            bkd,
            matrix,
            pivot_rule=RankRevealingQR(bkd),
            block_widths=[2, 2],
        )
        lower, upper = factorizer.factorize(4)
        return bkd.concatenate(
            [
                bkd.diag(upper),
                bkd.reshape(lower, (-1,)),
                bkd.reshape(factorizer.rotation(), (-1,)),
            ]
        )

    t0 = bkd.zeros((1,))
    jac = bkd.jacobian(factors, t0)
    eps = 1e-6
    fd = (factors(t0 + eps) - factors(t0 - eps)) / (2 * eps)
    bkd.assert_allclose(jac[:, 0], fd, rtol=1e-6, atol=1e-8)
