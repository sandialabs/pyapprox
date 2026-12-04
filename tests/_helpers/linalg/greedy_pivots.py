"""Reference rows of the pivot rules of
:class:`~pyapprox.linalg.pivoted_lu.BlockPivotedLU`, sharing nothing with
it but the rule: partial pivoting by the textbook elimination, one rank-1
update per pivot; block QR pivoting by a dense Schur complement and
LAPACK's column-pivoted QR, block by block, on NumPy copies."""

from typing import List, Optional, Tuple

import numpy as np
import scipy.linalg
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


def qr_block_pivots(
    matrix: NDArray[np.float64], widths: List[int], npivots: int
) -> Tuple[List[int], NDArray[np.float64]]:
    """Rows chosen block by block by column-pivoted QR, and ``H``.

    For each column block, the rows not yet chosen are reduced against the
    chosen ones in the coordinates ``matrix[:, :c] @ H.T`` of the blocks
    before (a dense Schur complement, invariant to the choice of
    orthonormal rows within a block), and ``scipy.linalg.qr(pivoting=True)``
    of the transposed remainder orders them; its first ``min(width,
    remaining, npivots - chosen)`` are taken. Every block must be of full
    numerical rank on the remaining rows.
    """
    nrows = matrix.shape[0]
    chosen: List[int] = []
    hblocks: List[NDArray[np.float64]] = []
    start = 0
    for width in widths:
        if len(chosen) >= npivots:
            break
        cols = matrix[:, start : start + width]
        rest = [ii for ii in range(nrows) if ii not in chosen]
        if chosen:
            coords = matrix[:, :start] @ scipy.linalg.block_diag(*hblocks).T
            resid = cols[rest] - coords[rest] @ np.linalg.solve(
                coords[chosen], cols[chosen]
            )
        else:
            resid = cols[rest]
        qmat, _, order = scipy.linalg.qr(resid.T, pivoting=True, mode="economic")
        take = min(width, len(rest), npivots - len(chosen))
        chosen.extend(rest[int(ii)] for ii in order[:take])
        hblocks.append(qmat[:, :take].T)
        start += width
    return chosen, scipy.linalg.block_diag(*hblocks)


def graded(nrows: int, ncols: int, seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    decay = np.exp(-0.2 * np.arange(ncols))[None, :]
    result: NDArray[np.float64] = rng.standard_normal((nrows, ncols)) * decay
    return result
