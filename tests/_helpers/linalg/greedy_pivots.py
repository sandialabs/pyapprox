"""Reference rows of partial pivoting: the textbook elimination, one rank-1
update per pivot on NumPy copies, sharing nothing with
:class:`~pyapprox.linalg.pivoted_lu.PivotedLUFactorizer` but the pivot
rule."""

from typing import List, Optional

import numpy as np
from numpy.typing import NDArray


def greedy_pivots(
    matrix: NDArray[np.float64], npivots: int, forced: Optional[List[int]] = None
) -> List[int]:
    """Rows chosen by partial pivoting, with ``forced`` rows taken first."""
    work = matrix.copy()
    rows = list(range(work.shape[0]))
    chosen: List[int] = []
    forced = forced or []
    for jj in range(npivots):
        if jj < len(forced):
            local = rows.index(forced[jj])
        else:
            local = int(np.argmax(np.abs(work[:, jj])))
        pivot_row = work[local].copy()
        chosen.append(rows[local])
        work = np.delete(work, local, axis=0)
        del rows[local]
        work -= np.outer(work[:, jj] / pivot_row[jj], pivot_row)
    return chosen


def graded(nrows: int, ncols: int, seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    decay = np.exp(-0.2 * np.arange(ncols))[None, :]
    result: NDArray[np.float64] = rng.standard_normal((nrows, ncols)) * decay
    return result
