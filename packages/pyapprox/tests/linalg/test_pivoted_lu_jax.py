"""BlockPivotedLU on the experimental ``JaxBkd`` (immutable arrays):
the same pivots as the greedy reference, through factorize, update,
add_rows, add_columns, initial pivots and rescaling.

JAX is optional, so the whole module is skipped without it.
"""

from typing import Callable

import numpy as np
import pytest

pytest.importorskip("jax")

import jax

from pyapprox.linalg.pivoted_lu import BlockPivotedLU, RankRevealingQR
from pyapprox.util.backends.jax import JaxBkd
from tests._helpers.linalg.greedy_pivots import graded, greedy_pivots, qr_block_pivots

# Annotated alias: jax.config.update is untyped in jax's stubs.
_update_config: Callable[[str, bool], None] = jax.config.update
_update_config("jax_enable_x64", True)


def test_factorize_update_extend_rescale() -> None:
    bkd = JaxBkd()
    matrix = graded(150, 30, 0)
    forced = [17, 3]
    factorizer: BlockPivotedLU[jax.Array] = BlockPivotedLU(
        bkd,
        bkd.asarray(matrix[:100, :20]),
        init_pivots=bkd.asarray(forced, dtype=bkd.index_dtype()),
    )
    factorizer.factorize(8)
    factorizer.add_rows(bkd.asarray(matrix[100:, :20]))
    factorizer.add_columns(bkd.asarray(matrix[:, 20:]))
    first = [int(ii) for ii in np.asarray(factorizer.pivots())]
    scale = np.random.default_rng(1).uniform(0.5, 2.0, 150)
    factorizer.rescale_rows(bkd.asarray(scale))
    factorizer.update(30)
    expected = greedy_pivots(scale[:, None] * matrix, 30, first)
    bkd.assert_allclose(
        factorizer.pivots(), bkd.asarray(expected, dtype=bkd.index_dtype())
    )
    lower, upper = factorizer.factors()
    bkd.assert_allclose(
        lower @ upper,
        bkd.asarray(scale[:, None] * matrix)[factorizer.pivots()],
        atol=1e-10,
    )


def test_rank_revealing_qr_blocks() -> None:
    bkd = JaxBkd()
    matrix = np.random.default_rng(2).standard_normal((60, 10))
    widths = [1, 2, 3, 4]
    factorizer: BlockPivotedLU[jax.Array] = BlockPivotedLU(
        bkd,
        bkd.asarray(matrix),
        pivot_rule=RankRevealingQR(bkd),
        block_widths=widths,
    )
    # Stop inside the third block and resume it.
    factorizer.factorize(4)
    lower, upper = factorizer.update(10)
    expected, _ = qr_block_pivots(matrix, widths, 10)
    bkd.assert_allclose(
        factorizer.pivots(), bkd.asarray(expected, dtype=bkd.index_dtype())
    )
    bkd.assert_allclose(
        bkd.asarray(matrix)[factorizer.pivots()],
        lower @ upper @ factorizer.rotation(),
        atol=1e-10,
    )
