"""Incremental LU factorization with row pivots chosen by an injected rule.

The default rule, partial pivoting, takes at step ``j`` the row with the
largest remaining entry of column ``j``. On a candidates-by-basis matrix
that is the greedy (discrete Leja) choice of candidate points, and the
first ``k`` pivots depend only on the first ``k`` columns.

:class:`BlockPivotedLU` keeps the factorization as a state that can be
advanced (``update``), extended (``add_rows``, ``add_columns``) and
rescaled (``rescale_rows``). It is left-looking and blocked: the next panel
of columns is reduced against the pivots found so far with one triangular
solve and one product, then factored by the pivot rule
(:class:`BlockPivotRuleProtocol`); :class:`PartialPivoting` calls the
backend's ``lu_factor`` (LAPACK ``getrf`` on every backend), so the work is
in BLAS-3 calls rather than one rank-1 update per pivot. Rows forced to be
the first pivots are factored by :class:`ForcedRows`, in their given order.
On column blocks (``block_widths``), :class:`RankRevealingQR` chooses each
block's pivots by a column-pivoted QR of the transposed block, which gives
least orthogonal interpolation; partial pivoting is its one-column case.

Because only columns of the original matrix are ever read, the matrix can
be a :class:`ColumnBlockOperatorProtocol` that evaluates columns on demand,
and a truncated factorization never reads the columns it does not need.
Every update is out of place, so the class runs on immutable (JAX) arrays
and keeps Torch graphs.

The row order stays on the device; the host reads one integer per panel,
the number of its pivots that pass the stopping test, which decides the
shapes of the next step. That dependence is why the factorization as a
whole is eager: under ``jit`` every panel would have a new shape.
"""

import copy
from dataclasses import dataclass
from typing import (
    Generic,
    List,
    Optional,
    Protocol,
    Self,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class ColumnBlockOperatorProtocol(Protocol[Array_co]):
    """A matrix read by blocks of columns."""

    def nrows(self) -> int:
        """Return the number of rows."""
        ...

    def ncols(self) -> int:
        """Return the number of columns."""
        ...

    def columns(self, start: int, stop: int) -> Array_co:
        """Return columns ``start:stop``. Shape: (nrows, stop - start)."""
        ...


@runtime_checkable
class RowScalableColumnOperatorProtocol(Protocol, Generic[Array]):
    """A column-block operator that can return itself with rows rescaled."""

    def nrows(self) -> int:
        """Return the number of rows."""
        ...

    def ncols(self) -> int:
        """Return the number of columns."""
        ...

    def columns(self, start: int, stop: int) -> Array:
        """Return columns ``start:stop``. Shape: (nrows, stop - start)."""
        ...

    def row_scaled(self, scale: Array) -> "RowScalableColumnOperatorProtocol[Array]":
        """Return ``diag(scale) @ self``; ``scale`` has shape (nrows,)."""
        ...


@runtime_checkable
class ExtendableColumnOperatorProtocol(Protocol, Generic[Array]):
    """A column-block operator that can be extended by rows and columns,
    which ``add_rows`` and ``add_columns`` need."""

    def nrows(self) -> int:
        """Return the number of rows."""
        ...

    def ncols(self) -> int:
        """Return the number of columns."""
        ...

    def columns(self, start: int, stop: int) -> Array:
        """Return columns ``start:stop``. Shape: (nrows, stop - start)."""
        ...

    def row_scaled(self, scale: Array) -> "ExtendableColumnOperatorProtocol[Array]":
        """Return ``diag(scale) @ self``; ``scale`` has shape (nrows,)."""
        ...

    def with_rows(self, rows: Array) -> "ExtendableColumnOperatorProtocol[Array]":
        """Return the operator with ``rows`` (nnew, ncols) appended."""
        ...

    def with_columns(self, cols: Array) -> "ExtendableColumnOperatorProtocol[Array]":
        """Return the operator with ``cols`` (nrows, nnew) appended."""
        ...


class DenseColumnBlockOperator(Generic[Array]):
    """A stored matrix read by blocks of columns.

    Parameters
    ----------
    matrix : Array
        Shape: (nrows, ncols).
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, matrix: Array, bkd: Backend[Array]) -> None:
        if matrix.ndim != 2:
            raise ValueError(f"matrix must be 2D, got shape {tuple(matrix.shape)}")
        self._matrix = matrix
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def nrows(self) -> int:
        """Return the number of rows."""
        return int(self._matrix.shape[0])

    def ncols(self) -> int:
        """Return the number of columns."""
        return int(self._matrix.shape[1])

    def columns(self, start: int, stop: int) -> Array:
        """Return columns ``start:stop``. Shape: (nrows, stop - start)."""
        return self._matrix[:, start:stop]

    def matrix(self) -> Array:
        """Return the stored matrix. Shape: (nrows, ncols)."""
        return self._matrix

    def with_rows(self, rows: Array) -> "DenseColumnBlockOperator[Array]":
        """Return the operator with ``rows`` (nnew, ncols) appended."""
        return DenseColumnBlockOperator(
            self._bkd.concatenate([self._matrix, rows], axis=0), self._bkd
        )

    def with_columns(self, cols: Array) -> "DenseColumnBlockOperator[Array]":
        """Return the operator with ``cols`` (nrows, nnew) appended."""
        return DenseColumnBlockOperator(
            self._bkd.concatenate([self._matrix, cols], axis=1), self._bkd
        )

    def row_scaled(self, scale: Array) -> "DenseColumnBlockOperator[Array]":
        """Return ``diag(scale) @ matrix``; ``scale`` has shape (nrows,)."""
        return DenseColumnBlockOperator(scale[:, None] * self._matrix, self._bkd)


class RowScaledColumnOperator(Generic[Array]):
    """``diag(scale) @ op`` for an operator that evaluates columns on demand.

    Parameters
    ----------
    operator : ColumnBlockOperatorProtocol[Array]
        The unscaled operator.
    scale : Array, optional
        Row scale. Shape: (nrows,). None leaves the rows unscaled.
    """

    def __init__(
        self,
        operator: ColumnBlockOperatorProtocol[Array],
        scale: Optional[Array] = None,
    ) -> None:
        if scale is not None and int(scale.shape[0]) != operator.nrows():
            raise ValueError(
                f"scale must have {operator.nrows()} entries, got {int(scale.shape[0])}"
            )
        self._operator = operator
        self._scale = scale

    def nrows(self) -> int:
        """Return the number of rows."""
        return self._operator.nrows()

    def ncols(self) -> int:
        """Return the number of columns."""
        return self._operator.ncols()

    def columns(self, start: int, stop: int) -> Array:
        """Return scaled columns ``start:stop``. Shape: (nrows, stop - start)."""
        cols = self._operator.columns(start, stop)
        return cols if self._scale is None else self._scale[:, None] * cols

    def row_scaled(self, scale: Array) -> "RowScaledColumnOperator[Array]":
        """Return the operator with its rows further scaled by ``scale``."""
        combined = scale if self._scale is None else self._scale * scale
        return RowScaledColumnOperator(self._operator, combined)


def swap_rows(matrix: Array, ii: int, jj: int, bkd: Backend[Array]) -> Array:
    """Return a copy of ``matrix`` with rows ``ii`` and ``jj`` exchanged."""
    order = list(range(int(matrix.shape[0])))
    order[ii], order[jj] = order[jj], order[ii]
    return matrix[bkd.asarray(order, dtype=bkd.index_dtype())]


def get_final_pivots_from_sequential_pivots(
    sequential_pivots: Array,
    npivots: int,
    bkd: Backend[Array],
) -> Array:
    """Convert sequential row swaps to the final row order.

    Parameters
    ----------
    sequential_pivots : Array
        Row ``ii`` was swapped with row ``sequential_pivots[ii]``, in order.
    npivots : int
        Total number of rows of the permutation.
    bkd : Backend[Array]
        Computational backend.

    Returns
    -------
    Array
        The row order after all swaps. Shape: (npivots,)
    """
    swaps = [bkd.to_int(sequential_pivots[ii]) for ii in range(len(sequential_pivots))]
    return bkd.asarray(_swaps_to_order(swaps, npivots), dtype=bkd.index_dtype())


def _swaps_to_order(swaps: List[int], nrows: int) -> List[int]:
    order = list(range(nrows))
    for ii, jj in enumerate(swaps):
        order[ii], order[jj] = order[jj], order[ii]
    return order


def _swaps_to_permutation(swaps: Array, nrows: int, bkd: Backend[Array]) -> Array:
    """The row order after LAPACK's sequential swaps, kept on the device:
    row ``ii`` was swapped with row ``swaps[ii]``, in order."""
    order = bkd.arange(nrows, dtype=bkd.index_dtype())
    for ii in range(int(swaps.shape[0])):
        jj = swaps[ii]
        row_ii, row_jj = order[ii], order[jj]
        order = bkd.index_update(order, ii, row_jj)
        order = bkd.index_update(order, jj, row_ii)
    return order


@dataclass(frozen=True)
class BlockPivots(Generic[Array]):
    """The row pivots and factors of one panel.

    With ``m`` pivots, ``panel[rows] = lower @ upper @ rotation`` on the
    pivot rows and, up to the residual the pivots leave, on the others;
    ``rotation`` None is the identity on the panel's first ``m`` columns.
    Keeping the first ``j`` pivots (the first ``j`` columns of ``lower``,
    the leading ``j x j`` block of ``upper``, the first ``j`` rows of
    ``rotation``) is the factorization a rule would give for ``j`` pivots.

    Attributes
    ----------
    rows : Array
        Order of the panel's rows: the first ``m`` are the pivots, in
        pivot order. Shape: (nrows,)
    lower : Array
        Unit lower trapezoidal factor, rows in the order ``rows``.
        Shape: (nrows, m)
    upper : Array
        Upper triangular factor; its diagonal is what the stopping test
        reads. Shape: (m, m)
    rotation : Array or None
        Orthonormal rows spanning the directions of the panel's columns
        that the pivots take, or None. Shape: (m, width)
    """

    rows: Array
    lower: Array
    upper: Array
    rotation: Optional[Array] = None


@runtime_checkable
class BlockPivotRuleProtocol(Protocol, Generic[Array]):
    """Chooses the row pivots of one panel and factors it.

    :class:`BlockPivotedLU` calls ``factor`` once per panel, on the panel
    reduced against the pivots found so far. The stopping test is the
    factorizer's, applied to the diagonal of ``upper``: the rule does not
    see the tolerances, since their reference, the largest pivot so far,
    spans panels.

    A rule returning no ``rotation`` (an LU rule) consumes one column per
    pivot, so its panels can be split anywhere. A rule returning one
    consumes the whole panel, which must then be a column block of the
    factorizer's ``block_widths``.
    """

    def factor(self, panel: Array, nforced: int) -> BlockPivots[Array]:
        """Pivot and factor ``panel``.

        Parameters
        ----------
        panel : Array
            The reduced panel. Shape: (nrows, width)
        nforced : int
            Its first ``nforced`` rows must be the first pivots, in order.

        Returns
        -------
        BlockPivots[Array]
            At most ``min(nrows, width)`` pivots.
        """
        ...


class ForcedRows(Generic[Array]):
    """Takes the panel's rows as pivots in their given order: no pivoting.

    The first ``width`` rows are factored by recursive halving: one
    triangular solve per off-diagonal block and one product for the Schur
    complement per level, a short loop only on leaf blocks. The other rows
    get their ``lower`` entries from one triangular solve.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    #: Rows of a leaf block in the recursive factorization.
    _LEAF = 32

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def factor(self, panel: Array, nforced: int) -> BlockPivots[Array]:
        """Factor ``panel`` without pivoting; ``nforced`` is not needed,
        every row keeps its place."""
        bkd = self._bkd
        nrows = int(panel.shape[0])
        width = min(int(panel.shape[1]), nrows)
        panel = panel[:, :width]
        lower, upper = self._lu_nopivot(panel[:width])
        if nrows > width:
            # A zero on the diagonal stops the factorization at that pivot,
            # so the rows below it are discarded; replace it here, on the
            # device, only so the solve does not fail.
            zero = bkd.equal(bkd.diag(upper), 0.0) * 1.0
            safe = upper + bkd.eye(width, dtype=upper.dtype) * zero[None, :]
            l21 = bkd.solve_triangular(safe.T, panel[width:].T, lower=True).T
            lower = bkd.concatenate([lower, l21], axis=0)
        return BlockPivots(bkd.arange(nrows, dtype=bkd.index_dtype()), lower, upper)

    def _lu_nopivot(self, block: Array) -> Tuple[Array, Array]:
        """Unit-lower ``L`` and upper ``U`` with ``block = L U``, no pivoting.

        A zero leaf pivot is replaced by one so the loop can finish; the
        zero stays on the diagonal of ``U`` and stops the factorization
        through the tolerance check.
        """
        bkd = self._bkd
        n = int(block.shape[0])
        if n <= self._LEAF:
            lcols: List[Array] = []
            urows: List[Array] = []
            work = block
            for jj in range(n):
                zeros = bkd.zeros((jj,), dtype=block.dtype)
                urow = bkd.concatenate([zeros, work[jj, jj:]])
                pivot = work[jj, jj]
                # Replace an exact zero by one on the device, no host read.
                pivot = pivot + bkd.equal(pivot, 0.0) * 1.0
                lcol = bkd.concatenate([zeros, work[jj:, jj] / pivot])
                work = work - lcol[:, None] * urow[None, :]
                lcols.append(lcol)
                urows.append(urow)
            return bkd.stack(lcols, axis=1), bkd.stack(urows, axis=0)
        half = n // 2
        l11, u11 = self._lu_nopivot(block[:half, :half])
        u12 = bkd.solve_triangular(
            l11, block[:half, half:], lower=True, unit_diagonal=True
        )
        l21 = bkd.solve_triangular(u11.T, block[half:, :half].T, lower=True).T
        l22, u22 = self._lu_nopivot(block[half:, half:] - l21 @ u12)
        zeros = bkd.zeros((half, n - half), dtype=block.dtype)
        lower = bkd.concatenate(
            [
                bkd.concatenate([l11, zeros], axis=1),
                bkd.concatenate([l21, l22], axis=1),
            ],
            axis=0,
        )
        upper = bkd.concatenate(
            [
                bkd.concatenate([u11, u12], axis=1),
                bkd.concatenate([zeros.T, u22], axis=1),
            ],
            axis=0,
        )
        return lower, upper

    def __repr__(self) -> str:
        return "ForcedRows()"


class PartialPivoting(Generic[Array]):
    """Takes as each pivot the row with the largest remaining entry of its
    column, after any forced rows.

    Free rows are factored by the backend's ``lu_factor`` (LAPACK
    ``getrf``), forced rows by :class:`ForcedRows`; a panel with both is
    factored forced columns first, then the rest reduced against them.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend; its ``lu_factor`` must accept tall matrices
        (NumPy, Torch and JAX do).
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self._forced = ForcedRows(bkd)

    def factor(self, panel: Array, nforced: int) -> BlockPivots[Array]:
        """Factor the first ``min(nrows, width)`` columns of ``panel``."""
        bkd = self._bkd
        nrows = int(panel.shape[0])
        width = min(int(panel.shape[1]), nrows)
        panel = panel[:, :width]
        if nforced >= width:
            return self._forced.factor(panel, nforced)
        if nforced == 0:
            return self._free(panel)
        head = self._forced.factor(panel[:, :nforced], nforced)
        l11 = head.lower[:nforced]
        u12 = bkd.solve_triangular(
            l11, panel[:nforced, nforced:], lower=True, unit_diagonal=True
        )
        tail = self._free(panel[nforced:, nforced:] - head.lower[nforced:] @ u12)
        zeros = bkd.zeros((nforced, width - nforced), dtype=panel.dtype)
        rows = bkd.concatenate(
            [bkd.arange(nforced, dtype=bkd.index_dtype()), tail.rows + nforced]
        )
        lower = bkd.concatenate(
            [
                bkd.concatenate([l11, zeros], axis=1),
                bkd.concatenate([head.lower[nforced:][tail.rows], tail.lower], axis=1),
            ],
            axis=0,
        )
        upper = bkd.concatenate(
            [
                bkd.concatenate([head.upper, u12], axis=1),
                bkd.concatenate([zeros.T, tail.upper], axis=1),
            ],
            axis=0,
        )
        return BlockPivots(rows, lower, upper)

    def _free(self, panel: Array) -> BlockPivots[Array]:
        bkd = self._bkd
        nrows, width = int(panel.shape[0]), int(panel.shape[1])
        lu, swaps = bkd.lu_factor(panel)
        rows = _swaps_to_permutation(swaps[:width], nrows, bkd)
        upper = bkd.triu(lu[:width])
        lower = bkd.tril(lu, k=-1) + bkd.eye(nrows, width, dtype=lu.dtype)
        return BlockPivots(rows, lower, upper)

    def __repr__(self) -> str:
        return "PartialPivoting()"


class RankRevealingQR(Generic[Array]):
    r"""Pivots by a column-pivoted QR of the transposed panel.

    ``panel.T = Q R`` with the panel's rows as columns: each step takes the
    row whose residual, after projecting out the directions already
    chosen, is largest (forced rows first, in order), and adds its
    normalized residual to ``Q``. So ``panel[rows] = R^T Q^T``:
    ``lower`` is ``R^T`` with unit diagonal, ``upper`` the diagonal of
    ``R`` (the residual norms, which decrease, so the factorizer's
    stopping test reveals the panel's numerical rank), and ``rotation``
    is ``Q^T``, orthonormal rows in the panel's column space. With one
    column it takes the largest entry: partial pivoting.

    Written in backend operations (``width`` greedy steps, each
    re-orthogonalized once), so the row order stays on the device and the
    factors are differentiable for fixed pivots; Torch has no pivoted QR.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def factor(self, panel: Array, nforced: int) -> BlockPivots[Array]:
        """Take ``min(nrows, width)`` greedy QR steps on ``panel.T``."""
        bkd = self._bkd
        nrows, width = int(panel.shape[0]), int(panel.shape[1])
        npiv = min(nrows, width)
        index = bkd.arange(nrows, dtype=bkd.index_dtype())
        # Residual of each row (a column here) after the chosen directions.
        resid = panel.T
        # 1 for rows not yet chosen, 0 for chosen ones.
        free = bkd.ones((nrows,), dtype=panel.dtype)
        qcols: List[Array] = []
        picks: List[Array] = []
        # Residual norm of each chosen row when chosen: the diagonal of R.
        rdiag: List[Array] = []
        for jj in range(npiv):
            if jj < nforced:
                pick = bkd.asarray(jj, dtype=bkd.index_dtype())
            else:
                # Chosen rows score -1, below any residual norm.
                norms = bkd.sum(resid * resid, axis=0) * free - (1.0 - free)
                pick = bkd.argmax(norms)
            column = resid[:, pick]
            rdiag.append(bkd.sqrt(bkd.sum(column * column)))
            qcol = self._normalized(column)
            if qcols:
                basis = bkd.stack(qcols, axis=1)
                qcol = self._normalized(qcol - basis @ (basis.T @ qcol))
            resid = resid - qcol[:, None] * (qcol[None, :] @ resid)
            free = free * (1.0 - bkd.equal(index, pick) * 1.0)
            qcols.append(qcol)
            picks.append(pick)
        qmat = bkd.stack(qcols, axis=1)
        chosen = bkd.stack(picks)
        # Chosen rows first in pick order, the others after in their order.
        key = bkd.arange(npiv, npiv + nrows, dtype=bkd.index_dtype())
        key = bkd.index_update(key, chosen, bkd.arange(npiv, dtype=key.dtype))
        rows = bkd.argsort(key)
        rmat = (qmat.T @ panel.T)[:, rows]
        # The diagonal is the residual norm at each pick, not R recomputed
        # from Q: once the rows are exhausted a residual is rounding noise,
        # and normalizing it makes a direction that can lie along the
        # earlier ones, so Q^T panel^T would report a pivot that is not
        # there. Steps past the first small norm are discarded anyway.
        diag = bkd.stack(rdiag)
        safe = diag + bkd.equal(diag, 0.0) * 1.0
        lower = bkd.tril(rmat.T / safe[None, :], k=-1) + bkd.eye(
            nrows, npiv, dtype=panel.dtype
        )
        upper = bkd.eye(npiv, dtype=panel.dtype) * diag[None, :]
        return BlockPivots(rows, lower, upper, qmat.T)

    def _normalized(self, vec: Array) -> Array:
        """``vec`` over its norm; a zero vector stays zero."""
        bkd = self._bkd
        norm = bkd.sqrt(bkd.sum(vec * vec))
        return vec / (norm + bkd.equal(norm, 0.0) * 1.0)

    def __repr__(self) -> str:
        return "RankRevealingQR()"


class BlockPivotedLU(Generic[Array]):
    """Incremental, left-looking, blocked LU with row pivots chosen by an
    injected rule, partial pivoting by default.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    matrix : Array or ColumnBlockOperatorProtocol[Array]
        Matrix to factorize, shape (nrows, ncols), stored, or an operator
        evaluating its columns on demand. ``add_rows`` and ``add_columns``
        need an :class:`ExtendableColumnOperatorProtocol` (a stored matrix
        is one).
    atol, rtol : float
        A pivot ``u_jj`` stops the factorization, as in ``allclose``, when
        ``|u_jj| < atol + rtol * max_{i <= j} |u_ii|``: relative to the
        largest pivot so far, so the test does not depend on the scale of
        the matrix nor on how the pivots are split into calls.
    init_pivots : Array, optional
        Distinct row indices to pivot on first, in order, before the
        pivot rule chooses. Shape: (nforced,)
    pivot_rule : BlockPivotRuleProtocol[Array], optional
        Chooses the pivots of each panel; :class:`PartialPivoting` by
        default. Panels of forced rows are passed to it with ``nforced``
        equal to their width, other panels with ``nforced = 0``.

    block_widths : Sequence[int], optional
        Widths of the column blocks, in column order, summing to ``ncols``.
        Each block is factored by one call of the rule, which may then
        return a ``rotation`` (:class:`RankRevealingQR`): the block's
        rows of ``H``. A block whose pivots fail the stopping test is then
        complete at its numerical rank and the factorization moves to the
        next block; a forced row failing it, or a failure under a rule
        without rotation, stops the factorization. ``update`` may stop
        inside a block and resume it later, after ``add_rows``,
        ``rescale_rows`` or ``add_columns(new_block=False)``: the block is
        refactored with its pivots first, as if it had not stopped. None
        (the default):
        no blocks, panels are split freely, and a rule must not return a
        rotation.

    Notes
    -----
    The factors satisfy ``matrix[pivots][:, :c] @ H.T == L @ U`` (see
    :meth:`factors`, :meth:`rotation`) on the consumed columns ``:c``; when
    every block has as many pivots as columns, ``H`` is orthogonal and this
    is ``P V = L U H``. A rank-deficient block keeps only the directions
    its pivots take: that is least orthogonal interpolation (Narayan, Xiu,
    SIAM J. Sci. Comput. 34(3), 2012), with partial pivoting the case of
    one-column blocks.

    Raises
    ------
    ValueError
        If ``atol`` or ``rtol`` is negative, ``init_pivots`` is not 1D,
        repeats a row or names a row outside the matrix, or
        ``block_widths`` are not positive or do not sum to ``ncols``.
    TypeError
        If ``pivot_rule`` does not satisfy :class:`BlockPivotRuleProtocol`.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> A = bkd.asarray([[4.0, 3.0], [6.0, 3.0]])
    >>> factorizer = BlockPivotedLU(bkd, A)
    >>> L, U = factorizer.factorize(2)
    """

    def __init__(
        self,
        bkd: Backend[Array],
        matrix: Union[Array, ColumnBlockOperatorProtocol[Array]],
        atol: float = 0.0,
        rtol: float = 1e-14,
        init_pivots: Optional[Array] = None,
        pivot_rule: Optional[BlockPivotRuleProtocol[Array]] = None,
        block_widths: Optional[Sequence[int]] = None,
    ) -> None:
        if atol < 0.0 or rtol < 0.0:
            raise ValueError(f"atol and rtol must be >= 0, got {atol}, {rtol}")
        if pivot_rule is None:
            pivot_rule = PartialPivoting(bkd)
        if not isinstance(pivot_rule, BlockPivotRuleProtocol):
            raise TypeError(
                "pivot_rule must satisfy BlockPivotRuleProtocol, got "
                f"{type(pivot_rule).__name__}"
            )
        self._pivot_rule = pivot_rule
        self._bkd = bkd
        self._operator: RowScalableColumnOperatorProtocol[Array]
        if isinstance(matrix, RowScalableColumnOperatorProtocol):
            self._operator = matrix
        elif isinstance(matrix, ColumnBlockOperatorProtocol):
            self._operator = RowScaledColumnOperator(matrix)
        else:
            self._operator = DenseColumnBlockOperator(matrix, bkd)
        self._atol = atol
        self._rtol = rtol
        self._init_pivots = self._checked_init_pivots(init_pivots)
        self._widths: Optional[List[int]] = None
        if block_widths is not None:
            widths = [int(w) for w in block_widths]
            if any(w <= 0 for w in widths) or sum(widths) != self._operator.ncols():
                raise ValueError(
                    "block_widths must be positive and sum to "
                    f"{self._operator.ncols()}, got {widths}"
                )
            self._widths = widths
        self._reset()

    def _checked_init_pivots(self, init_pivots: Optional[Array]) -> Optional[Array]:
        if init_pivots is None:
            return None
        bkd = self._bkd
        if init_pivots.ndim != 1:
            raise ValueError(
                f"init_pivots must be 1D, got shape {tuple(init_pivots.shape)}"
            )
        nrows = self._operator.nrows()
        if bkd.to_bool(bkd.any((init_pivots < 0) | (init_pivots >= nrows))):
            raise ValueError(f"init_pivots must be row indices in [0, {nrows})")
        if int(bkd.unique(init_pivots).shape[0]) != int(init_pivots.shape[0]):
            raise ValueError("init_pivots must not repeat a row")
        return init_pivots

    def _reset(self) -> None:
        bkd = self._bkd
        self._order: Array = bkd.arange(self._operator.nrows(), dtype=bkd.index_dtype())
        # L: (nrows, k) unit lower trapezoidal, rows in pivot order.
        # U: (k, k) upper triangular.
        self._L: Optional[Array] = None
        self._U: Optional[Array] = None
        # H: (k, ncols consumed), block diagonal; None is the identity
        # (every rule so far returned no rotation, so ncols consumed is k).
        self._H: Optional[Array] = None
        self._ncols = 0
        # Rows to pivot on first, in order: init_pivots, or after reopening
        # a block, the pivots so far followed by the init_pivots not reached.
        self._forced: Optional[Array] = self._init_pivots
        # The last block factored with a rotation: (first column, pivots).
        # It is refactored, its pivots forced, before going on when it
        # stopped at the target with directions left (open) or its columns
        # were extended (stale).
        self._last_rotation: Optional[Tuple[int, int]] = None
        self._open_block = False
        self._stale_block = False
        # Each block factored with a rotation, in order: [first column,
        # width, first pivot, pivots]; insert_pivot_rows reads and grows it.
        self._blocks: List[List[int]] = []
        # Largest pivot magnitude so far, shape (1,); the rtol reference.
        self._pivot_max: Optional[Array] = None
        self._termination_flag = -1
        self._termination_msg = ""

    # ---- queries -------------------------------------------------------
    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def copy(self) -> Self:
        """Return an independent factorization in the same state.

        Every update replaces its arrays and operators rather than writing
        into them, so the copy shares them and duplicates only the block
        bookkeeping; changing either object leaves the other as it was.
        """
        twin = copy.copy(self)
        twin._widths = None if self._widths is None else list(self._widths)
        twin._blocks = [list(block) for block in self._blocks]
        return twin

    def npivots(self) -> int:
        """Return number of completed pivots."""
        return 0 if self._L is None else int(self._L.shape[1])

    def pivots(self) -> Array:
        """Return the pivot (row) indices so far."""
        return self._order[: self.npivots()]

    def success(self) -> bool:
        """Return True if the last factorization completed."""
        return self._termination_flag == 0

    def termination_message(self) -> str:
        """Return the termination status message."""
        return self._termination_msg

    def factors(self) -> Tuple[Array, Array]:
        """Return ``L`` (k, k) unit lower and ``U`` (k, k) upper triangular,
        with ``L @ U == matrix[pivots][:, :c] @ H.T`` for ``H`` (k, c) of
        :meth:`rotation`; without rotations ``H`` is the identity and this
        is ``matrix[pivots][:, :k]``."""
        if self._L is None or self._U is None:
            empty = self._bkd.zeros((0, 0))
            return empty, empty
        k = self.npivots()
        return self._L[:k], self._U

    def rotation(self) -> Array:
        """Return ``H`` (k, c), with ``c`` the columns consumed so far: block
        diagonal over the column blocks, orthonormal rows within each; the
        identity (c == k) when the rule returns no rotation."""
        if self._H is None:
            return self._bkd.eye(self.npivots())
        return self._H

    # ---- advancing -----------------------------------------------------
    def factorize(
        self, npivots: int, init_pivots: Optional[Array] = None
    ) -> Tuple[Array, Array]:
        """Restart and factorize to ``npivots`` pivots.

        Returns
        -------
        Tuple[Array, Array]
            ``L`` and ``U``, see :meth:`factors`.
        """
        if init_pivots is not None:
            self._init_pivots = self._checked_init_pivots(init_pivots)
        self._reset()
        return self.update(npivots)

    def update(self, npivots: int) -> Tuple[Array, Array]:
        """Continue the factorization to ``npivots`` pivots.

        Returns
        -------
        Tuple[Array, Array]
            ``L`` and ``U``, see :meth:`factors`.
        """
        target = min(npivots, self._operator.nrows(), self._operator.ncols())
        if self._widths is not None:
            self._update_blocks(max(target, self.npivots()), self._widths)
            return self.factors()
        nforced = 0
        if self._init_pivots is not None:
            nforced = min(int(self._init_pivots.shape[0]), target)
        if self.npivots() < nforced:
            if not self._advance(nforced - self.npivots(), forced=True):
                return self.factors()
        if self.npivots() < target:
            if not self._advance(target - self.npivots(), forced=False):
                return self.factors()
        self._termination_flag = 0
        self._termination_msg = "Factorization completed successfully"
        return self.factors()

    def _reduced_panel(self, width: int) -> Tuple[Array, Optional[Array]]:
        """The next ``width`` columns reduced against the pivots so far: the
        Schur-complement panel (rows ``k:``, pivot order) and
        ``L[:k]^{-1}`` applied to the pivot rows (k, width)."""
        bkd = self._bkd
        k = self.npivots()
        cols = self._operator.columns(self._ncols, self._ncols + width)[self._order]
        if self._L is None:
            return cols, None
        u12 = bkd.solve_triangular(
            self._L[:k], cols[:k], lower=True, unit_diagonal=True
        )
        return cols[k:] - self._L[k:] @ u12, u12

    def _first_small_pivot(self, upper: Array) -> int:
        """Return the number of leading diagonal entries that pass the
        stopping test, recording the termination if one fails it."""
        first = self._npassing(upper)
        if first < int(upper.shape[0]):
            self._stop_at(upper, first)
        return first

    def _npassing(self, upper: Array) -> int:
        """Return the number of leading diagonal entries that pass the
        stopping test.

        The running maximum of the pivot magnitudes, the ``rtol``
        reference, is a row maximum of a lower-triangular matrix, and the
        first failure an ``argmax``, so the host reads one integer.
        """
        bkd = self._bkd
        diag = bkd.abs(bkd.diag(upper))
        n = int(diag.shape[0])
        running = bkd.max(bkd.tril(bkd.ones((n, n), dtype=diag.dtype) * diag), axis=1)
        if self._pivot_max is not None:
            running = bkd.maximum(running, self._pivot_max)
        failed = (diag < self._atol + self._rtol * running) * 1.0
        # A sentinel one past the end: argmax is n when every pivot passes.
        sentinel = bkd.ones((1,), dtype=failed.dtype)
        return bkd.to_int(bkd.argmax(bkd.concatenate([failed, sentinel])))

    def _stop_at(self, upper: Array, index: int) -> None:
        bkd = self._bkd
        self._termination_flag = 1
        self._termination_msg = (
            f"pivot {bkd.to_float(bkd.abs(upper[index, index])):.2e} is too "
            "small. Stopping factorization."
        )

    def _advance(self, width: int, forced: bool) -> bool:
        k = self.npivots()
        schur, u12 = self._reduced_panel(width)
        nrest = int(schur.shape[0])
        width = min(width, nrest)
        front: Optional[Array] = None
        if forced:
            if self._init_pivots is None:
                raise ValueError("forced pivots need init_pivots")
            front = self._forced_first(self._init_pivots[k : k + width], nrest)
            schur = schur[front]
        pivots = self._pivot_rule.factor(schur[:, :width], width if forced else 0)
        if pivots.rotation is not None:
            raise ValueError(
                f"{self._pivot_rule!r} returns a rotation, so it factors whole "
                "column blocks: pass block_widths"
            )
        perm = pivots.rows if front is None else front[pivots.rows]
        lower, upper = pivots.lower, pivots.upper
        good = self._first_small_pivot(upper)
        if good < width:
            if good > 0:
                # Keep the pivots that passed: redo the panel at that width.
                flag, msg = self._termination_flag, self._termination_msg
                self._advance(good, forced)
                self._termination_flag, self._termination_msg = flag, msg
            return False
        self._commit(perm, lower, upper, u12, None, width)
        return True

    def _update_blocks(self, target: int, widths: List[int]) -> None:
        """Factor column block after block until ``target`` pivots."""
        if self._stale_block or (self._open_block and self.npivots() < target):
            self._reopen_last_block()
        forced = self._forced
        nforced_total = 0 if forced is None else min(int(forced.shape[0]), target)
        while self.npivots() < target:
            block = self._nconsumed_blocks(widths)
            if block == len(widths):
                break
            k = self.npivots()
            start = self._ncols
            width = sum(widths[: block + 1]) - start
            schur, u12 = self._reduced_panel(width)
            nrest = int(schur.shape[0])
            nforced = max(0, min(nforced_total - k, width, nrest))
            front: Optional[Array] = None
            if nforced > 0 and forced is not None:
                front = self._forced_first(forced[k : k + nforced], nrest)
                schur = schur[front]
            pivots = self._pivot_rule.factor(schur, nforced)
            good = self._npassing(pivots.upper)
            keep = min(good, target - k)
            rotation = pivots.rotation
            consumed = width if rotation is not None else keep
            perm = pivots.rows if front is None else front[pivots.rows]
            self._commit(
                perm,
                pivots.lower[:, :keep],
                pivots.upper[:keep, :keep],
                u12,
                None if rotation is None else rotation[:keep],
                consumed,
            )
            if rotation is None:
                self._last_rotation = None
            else:
                self._last_rotation = (start, keep)
                self._blocks.append([start, width, k, keep])
                self._open_block = keep < good
            npiv = int(pivots.upper.shape[0])
            if good < nforced or (rotation is None and keep == good < npiv):
                # A forced row, or a pivot of a rule that cannot skip
                # directions, failed: stop.
                self._stop_at(pivots.upper, good)
                return
        if self.npivots() < target:
            self._termination_flag = 1
            self._termination_msg = (
                f"columns exhausted at {self.npivots()} pivots of {target}: "
                "the column blocks are numerically rank deficient"
            )
            return
        self._termination_flag = 0
        self._termination_msg = "Factorization completed successfully"

    def _nconsumed_blocks(self, widths: List[int]) -> int:
        """Number of leading blocks whose columns are all consumed."""
        end = 0
        for count, width in enumerate(widths):
            end += width
            if end > self._ncols:
                return count
        return len(widths)

    def _reopen_last_block(self) -> None:
        """Undo the last block factored with a rotation, keeping its pivots
        as forced rows in their order, so the next call refactors it.

        Greedy QR with its first ``j`` choices forced makes the same ``j``
        steps, so this resumes the block as if it had never stopped, on the
        rows and columns it has now (rows added, rows rescaled, columns
        appended to it).
        """
        bkd = self._bkd
        self._open_block = self._stale_block = False
        if self._last_rotation is None:
            return
        start, nblock = self._last_rotation
        self._last_rotation = None
        self._blocks.pop()
        k = self.npivots()
        k0 = k - nblock
        pending: List[Array] = [self._order[:k]]
        if self._forced is not None and int(self._forced.shape[0]) > k:
            pending.append(self._forced[k:])
        self._forced = bkd.concatenate(pending)
        if self._H is not None:
            self._H = self._H[:k0, :start]
        self._ncols = start
        if k0 == 0 or self._L is None or self._U is None:
            self._L = self._U = self._pivot_max = None
            return
        self._L = self._L[:, :k0]
        self._U = self._U[:k0, :k0]
        self._pivot_max = bkd.max(bkd.abs(bkd.diag(self._U)), keepdims=True)

    def _forced_first(self, forced: Array, nrest: int) -> Array:
        """Permutation of the unpivoted rows putting the ``forced`` rows
        first, in their given order, the others after in their order."""
        bkd = self._bkd
        rest = self._order[self.npivots() :]
        # Local position of each forced row among the unpivoted rows.
        local = bkd.argmax((rest[None, :] == forced[:, None]) * 1, axis=1)
        nforced = int(forced.shape[0])
        key = bkd.arange(nforced, nforced + nrest, dtype=bkd.index_dtype())
        key = bkd.index_update(key, local, bkd.arange(nforced, dtype=key.dtype))
        return bkd.argsort(key)

    def _commit(
        self,
        perm: Array,
        lpanel: Array,
        upanel: Array,
        u12: Optional[Array],
        rotation: Optional[Array],
        consumed: int,
    ) -> None:
        """Append ``width`` pivots taking ``consumed`` columns: ``lpanel``
        (nrest, width), ``upanel`` (width, width), ``rotation`` (width,
        consumed) or None (``consumed == width``)."""
        bkd = self._bkd
        k = self.npivots()
        width = int(upanel.shape[0])
        if rotation is not None or self._H is not None:
            self._extend_rotation(rotation, width, consumed)
        self._ncols += consumed
        if width == 0:
            return
        if u12 is not None:
            u12 = u12[:, :consumed]
            if rotation is not None:
                u12 = u12 @ rotation.T
        self._order = bkd.concatenate([self._order[:k], self._order[k:][perm]])
        panel_max = bkd.max(bkd.abs(bkd.diag(upanel)), keepdims=True)
        self._pivot_max = (
            panel_max
            if self._pivot_max is None
            else bkd.maximum(self._pivot_max, panel_max)
        )
        if self._L is None or self._U is None or u12 is None:
            self._L, self._U = lpanel, upanel
            return
        lold = bkd.concatenate([self._L[:k], self._L[k:][perm]], axis=0)
        lnew = bkd.concatenate(
            [bkd.zeros((k, width), dtype=lpanel.dtype), lpanel], axis=0
        )
        self._L = bkd.concatenate([lold, lnew], axis=1)
        top = bkd.concatenate([self._U, u12], axis=1)
        bottom = bkd.concatenate(
            [bkd.zeros((width, k), dtype=upanel.dtype), upanel], axis=1
        )
        self._U = bkd.concatenate([top, bottom], axis=0)

    def _extend_rotation(
        self, rotation: Optional[Array], width: int, consumed: int
    ) -> None:
        """Append the block ``rotation`` (width, consumed) to ``H``
        block-diagonally; None is the identity."""
        bkd = self._bkd
        k = self.npivots()
        dtype = bkd.real_dtype() if rotation is None else rotation.dtype
        old = self._H if self._H is not None else bkd.eye(k, dtype=dtype)
        block = rotation if rotation is not None else bkd.eye(width, dtype=dtype)
        self._H = bkd.concatenate(
            [
                bkd.concatenate([old, bkd.zeros((k, consumed), dtype=dtype)], axis=1),
                bkd.concatenate(
                    [bkd.zeros((width, self._ncols), dtype=dtype), block], axis=1
                ),
            ],
            axis=0,
        )

    # ---- extending and rescaling ---------------------------------------
    def _extendable(self) -> ExtendableColumnOperatorProtocol[Array]:
        operator = self._operator
        if not isinstance(operator, ExtendableColumnOperatorProtocol):
            raise TypeError(
                f"{type(operator).__name__} does not satisfy "
                "ExtendableColumnOperatorProtocol (with_rows, with_columns); "
                "factorize a stored matrix, or an operator that already has "
                "the new rows or columns"
            )
        return operator

    def add_columns(self, new_cols: Array, new_block: bool = True) -> None:
        """Append columns (nrows, nnew); they are read when pivots reach them.

        Parameters
        ----------
        new_cols : Array
            Shape: (nrows, nnew)
        new_block : bool
            With ``block_widths``: True makes the columns a new block;
            False appends them to the last block, which, if it was factored
            with a rotation, is refactored at the next :meth:`update` with
            its pivots kept first.

        Raises
        ------
        TypeError
            If the matrix is not an :class:`ExtendableColumnOperatorProtocol`.
        ValueError
            If ``new_cols`` has the wrong number of rows, or ``new_block``
            is False without ``block_widths``.
        """
        operator = self._extendable()
        if int(new_cols.shape[0]) != operator.nrows():
            raise ValueError("new_cols has the wrong number of rows")
        if self._widths is None and not new_block:
            raise ValueError("new_block=False needs block_widths")
        self._operator = operator.with_columns(new_cols)
        if self._widths is None:
            return
        nnew = int(new_cols.shape[1])
        if new_block:
            self._widths.append(nnew)
            return
        last_start = sum(self._widths[:-1])
        self._widths[-1] += nnew
        if self._last_rotation is not None and self._last_rotation[0] == last_start:
            self._stale_block = True

    def add_rows(self, new_rows: Array) -> None:
        """Append candidate rows (nnew, ncols).

        Raises
        ------
        TypeError
            If the matrix is not an :class:`ExtendableColumnOperatorProtocol`.
        """
        bkd = self._bkd
        operator = self._extendable()
        if int(new_rows.shape[1]) != operator.ncols():
            raise ValueError("new_rows has the wrong number of columns")
        nold = operator.nrows()
        self._operator = operator.with_rows(new_rows)
        if self._L is not None and self._U is not None:
            # l_new U = new_rows[:, :c] H^T  <=>  U^T l_new^T = (...)^T
            coords = new_rows[:, : self._ncols]
            if self._H is not None:
                coords = coords @ self._H.T
            l_new = bkd.solve_triangular(self._U.T, coords.T, lower=True).T
            self._L = bkd.concatenate([self._L, l_new], axis=0)
        new_order = bkd.arange(
            nold, nold + int(new_rows.shape[0]), dtype=bkd.index_dtype()
        )
        self._order = bkd.concatenate([self._order, new_order])

    def insert_pivot_rows(self, new_rows: Array) -> None:
        """Append rows (nnew, ncols) that must become pivots, one at a time.

        For interpolation at given points (Narayan, Xiu 2012, Algorithm 2):
        each row joins the first factored column block that has a free
        direction (fewer pivots than columns) in which its residual, after
        eliminating the pivots before that block's end, passes the stopping
        test; ``L``, ``U`` and ``H`` are extended in place and later blocks
        are not refactored. A row no factored block takes is factored into
        the next blocks, as the only candidate, until one takes it. If none
        does, insertion stops as :meth:`update` does: :meth:`success` is
        False, and that row and the rows after it stay candidates.

        Unlike :meth:`add_rows`, which adds candidates a later
        :meth:`update` may or may not choose, every row inserted here is a
        pivot. The later pivots' coefficients on a new direction are zero
        in exact arithmetic (their residuals in that block passed no test)
        and are kept as computed, so the identity holds for those rows to
        within that size.

        Raises
        ------
        ValueError
            Without ``block_widths``, if a row of the matrix is not a pivot,
            if the rule returns no rotation, or if ``new_rows`` has the
            wrong shape.
        TypeError
            If the matrix is not an :class:`ExtendableColumnOperatorProtocol`.
        """
        operator = self._extendable()
        if self._widths is None:
            raise ValueError("insert_pivot_rows needs block_widths")
        if new_rows.ndim != 2 or int(new_rows.shape[1]) != operator.ncols():
            raise ValueError(
                f"new_rows must have shape (nnew, {operator.ncols()}), got "
                f"{tuple(new_rows.shape)}"
            )
        if self._stale_block:
            self.update(self.npivots())
        nnew, nold = int(new_rows.shape[0]), self.npivots()
        for ii in range(nnew):
            self._insert_pivot_row(new_rows[ii : ii + 1])
            # update caps its target at the columns, so with every column
            # consumed it reports success without a new pivot: count them.
            if self.npivots() < nold + ii + 1:
                if ii + 1 < nnew:
                    self.add_rows(new_rows[ii + 1 :])
                self._termination_flag = 1
                self._termination_msg = (
                    f"new row {ii} has no free direction in any column block; "
                    f"it and the {nnew - ii - 1} rows after it are candidates"
                )
                return

    def _insert_pivot_row(self, row: Array) -> None:
        k = self.npivots()
        if k != self._operator.nrows():
            raise ValueError(
                f"insert_pivot_rows needs every row to be a pivot, but {k} of "
                f"{self._operator.nrows()} are; add candidates with add_rows"
            )
        if k > 0 and self._H is None:
            raise ValueError(
                f"insert_pivot_rows needs a pivot rule returning a rotation, "
                f"got {self._pivot_rule!r}"
            )
        if k > 0:
            for index in range(len(self._blocks)):
                if self._place_in_block(row, index):
                    return
        self.add_rows(row)
        self.update(k + 1)

    def _place_in_block(self, row: Array, index: int) -> bool:
        """Insert ``row`` (1, ncols) as the last pivot of factored block
        ``index`` if it has a free direction there; return whether it did.
        Every row of the matrix is a pivot."""
        bkd = self._bkd
        start, width, first, nblock = self._blocks[index]
        if nblock >= width or self._L is None or self._U is None:
            return False
        if self._H is None or self._pivot_max is None:
            return False
        lmat, umat, hmat = self._L, self._U, self._H
        k = self.npivots()
        t = first + nblock
        cols = self._operator.columns(start, start + width)[self._order]
        # Pivot rows before t reduced against each other: rows of U before
        # projecting on the block's directions. Shape: (t, width)
        reduced = bkd.solve_triangular(
            lmat[:t, :t], cols[:t], lower=True, unit_diagonal=True
        )
        coords = row[:, : self._ncols] @ hmat.T
        # The row's coefficients on the pivots before t. Shape: (1, t)
        lrow = bkd.solve_triangular(umat[:t, :t].T, coords[:, :t].T, lower=True).T
        resid = row[:, start : start + width] - lrow @ reduced
        hblock = hmat[first:t, start : start + width]
        resid = resid - (resid @ hblock.T) @ hblock
        norm = bkd.sqrt(bkd.sum(resid * resid))
        threshold = self._atol + self._rtol * bkd.to_float(self._pivot_max[0])
        if bkd.to_float(norm) < threshold:
            return False
        dtype = lmat.dtype
        qrow = resid / norm
        diag = bkd.reshape(norm, (1, 1))
        ucol = reduced @ qrow.T
        urow = coords[:, t:] - lrow @ umat[:t, t:]
        lcol = (cols[t:] @ qrow.T - lmat[t:, :t] @ ucol) / norm
        zeros = bkd.zeros
        self._U = bkd.concatenate(
            [
                bkd.concatenate([umat[:t, :t], ucol, umat[:t, t:]], axis=1),
                bkd.concatenate([zeros((1, t), dtype=dtype), diag, urow], axis=1),
                bkd.concatenate(
                    [zeros((k - t, t + 1), dtype=dtype), umat[t:, t:]], axis=1
                ),
            ],
            axis=0,
        )
        self._L = bkd.concatenate(
            [
                bkd.concatenate(
                    [lmat[:t, :t], zeros((t, k - t + 1), dtype=dtype)], axis=1
                ),
                bkd.concatenate(
                    [
                        lrow,
                        bkd.ones((1, 1), dtype=dtype),
                        zeros((1, k - t), dtype=dtype),
                    ],
                    axis=1,
                ),
                bkd.concatenate([lmat[t:, :t], lcol, lmat[t:, t:]], axis=1),
            ],
            axis=0,
        )
        hrow = bkd.concatenate(
            [
                zeros((1, start), dtype=dtype),
                qrow,
                zeros((1, self._ncols - start - width), dtype=dtype),
            ],
            axis=1,
        )
        self._H = bkd.concatenate([hmat[:t], hrow, hmat[t:]], axis=0)
        nold = self._operator.nrows()
        self._operator = self._extendable().with_rows(row)
        new_index = bkd.asarray([nold], dtype=bkd.index_dtype())
        self._order = bkd.concatenate([self._order[:t], new_index, self._order[t:]])
        self._pivot_max = bkd.maximum(self._pivot_max, bkd.reshape(norm, (1,)))
        self._blocks[index][3] += 1
        for later in self._blocks[index + 1 :]:
            later[2] += 1
        if self._last_rotation is not None and self._last_rotation[0] == start:
            self._last_rotation = (start, self._last_rotation[1] + 1)
        return True

    def rescale_rows(self, scale: Array) -> None:
        r"""Factorize ``diag(scale) @ matrix`` instead, keeping the pivots.

        With the pivot order fixed,
        :math:`D A = (D_o L D_p^{-1})(D_p U)`, with :math:`D_o` the scale in
        pivot order and :math:`D_p` its entries at the pivots, so the
        factors are rescaled in O(nrows k) rather than recomputed, and later
        pivots see the rescaled matrix. This changes Leja weights (a
        density, or a Christoffel function that changes as the basis grows)
        without refactoring.

        Parameters
        ----------
        scale : Array
            Positive row scale in the original row order. Shape: (nrows,)
        """
        bkd = self._bkd
        if scale.ndim != 1 or int(scale.shape[0]) != self._operator.nrows():
            raise ValueError(
                f"scale must have shape ({self._operator.nrows()},), "
                f"got {tuple(scale.shape)}"
            )
        self._operator = self._operator.row_scaled(scale)
        if self._L is None or self._U is None:
            return
        k = self.npivots()
        ordered = scale[self._order]
        self._L = ordered[:, None] * self._L / ordered[None, :k]
        self._U = ordered[:k, None] * self._U
        self._pivot_max = bkd.max(bkd.abs(bkd.diag(self._U)), keepdims=True)

    def __repr__(self) -> str:
        nrows, ncols = self._operator.nrows(), self._operator.ncols()
        head = f"BlockPivotedLU(nrows={nrows}, ncols={ncols}, {self._pivot_rule!r}"
        if self.npivots() == 0:
            return f"{head})"
        return f"{head}, npivots={self.npivots()}, msg={self.termination_message()})"
