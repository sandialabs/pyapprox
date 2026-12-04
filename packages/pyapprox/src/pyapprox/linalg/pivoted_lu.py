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

from dataclasses import dataclass
from typing import Generic, List, Optional, Protocol, Tuple, Union, runtime_checkable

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
    """The row pivots and LU factors of one panel.

    Attributes
    ----------
    rows : Array
        Order of the panel's rows: the first ``width`` are the pivots, in
        pivot order. Shape: (nrows,)
    lower : Array
        Unit lower trapezoidal factor, rows in the order ``rows``.
        Shape: (nrows, width)
    upper : Array
        Upper triangular factor; ``panel[rows][:width] = lower[:width] @
        upper``. Shape: (width, width)
    """

    rows: Array
    lower: Array
    upper: Array


@runtime_checkable
class BlockPivotRuleProtocol(Protocol, Generic[Array]):
    """Chooses the row pivots of one panel and factors it.

    :class:`BlockPivotedLU` calls ``factor`` once per panel, on the panel
    reduced against the pivots found so far. The stopping test is the
    factorizer's, applied to the diagonal of ``upper``: the rule does not
    see the tolerances, since their reference, the largest pivot so far,
    spans panels.
    """

    def factor(self, panel: Array, nforced: int) -> BlockPivots[Array]:
        """Pivot and factor ``panel``.

        Parameters
        ----------
        panel : Array
            The reduced panel, with at least as many rows as columns.
            Shape: (nrows, width)
        nforced : int
            Its first ``nforced`` rows must be the first pivots, in order.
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
        nrows, width = int(panel.shape[0]), int(panel.shape[1])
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

    A panel of free rows is factored by the backend's ``lu_factor``
    (LAPACK ``getrf``); a panel of forced rows by :class:`ForcedRows`.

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
        """Factor ``panel``, whose rows must be all forced or all free.

        Raises
        ------
        ValueError
            If ``0 < nforced < width``.
        """
        bkd = self._bkd
        nrows, width = int(panel.shape[0]), int(panel.shape[1])
        if nforced >= width:
            return self._forced.factor(panel, nforced)
        if nforced > 0:
            raise ValueError(
                "PartialPivoting factors a panel of only forced or only free "
                f"rows, got {nforced} forced rows in a panel of width {width}"
            )
        lu, swaps = bkd.lu_factor(panel)
        rows = _swaps_to_permutation(swaps[:width], nrows, bkd)
        upper = bkd.triu(lu[:width])
        lower = bkd.tril(lu, k=-1) + bkd.eye(nrows, width, dtype=lu.dtype)
        return BlockPivots(rows, lower, upper)

    def __repr__(self) -> str:
        return "PartialPivoting()"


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

    Raises
    ------
    ValueError
        If ``atol`` or ``rtol`` is negative, or ``init_pivots`` is not 1D,
        repeats a row or names a row outside the matrix.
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
        # Largest pivot magnitude so far, shape (1,); the rtol reference.
        self._pivot_max: Optional[Array] = None
        self._termination_flag = -1
        self._termination_msg = ""

    # ---- queries -------------------------------------------------------
    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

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
        with ``L @ U == matrix[pivots][:, :k]``."""
        if self._L is None or self._U is None:
            empty = self._bkd.zeros((0, 0))
            return empty, empty
        k = self.npivots()
        return self._L[:k], self._U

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
        """Columns ``k:k+width`` reduced against the pivots so far: the
        Schur-complement panel (rows ``k:``, pivot order) and the new
        ``U`` block (k, width)."""
        bkd = self._bkd
        k = self.npivots()
        cols = self._operator.columns(k, k + width)[self._order]
        if self._L is None:
            return cols, None
        u12 = bkd.solve_triangular(
            self._L[:k], cols[:k], lower=True, unit_diagonal=True
        )
        return cols[k:] - self._L[k:] @ u12, u12

    def _first_small_pivot(self, upper: Array) -> int:
        """Return the number of leading diagonal entries that pass the
        stopping test, recording the termination if one fails it.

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
        first = bkd.to_int(bkd.argmax(bkd.concatenate([failed, sentinel])))
        if first < n:
            self._termination_flag = 1
            self._termination_msg = (
                f"pivot {bkd.to_float(diag[first]):.2e} is too small. "
                "Stopping factorization."
            )
        return first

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
        self._commit(perm, lower, upper, u12)
        return True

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
        self, perm: Array, lpanel: Array, upanel: Array, u12: Optional[Array]
    ) -> None:
        bkd = self._bkd
        k = self.npivots()
        width = int(upanel.shape[0])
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

    def add_columns(self, new_cols: Array) -> None:
        """Append columns (nrows, nnew); they are read when pivots reach them.

        Raises
        ------
        TypeError
            If the matrix is not an :class:`ExtendableColumnOperatorProtocol`.
        """
        operator = self._extendable()
        if int(new_cols.shape[0]) != operator.nrows():
            raise ValueError("new_cols has the wrong number of rows")
        self._operator = operator.with_columns(new_cols)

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
            k = self.npivots()
            # l_new U = new_rows[:, :k]  <=>  U^T l_new^T = new_rows[:, :k]^T
            l_new = bkd.solve_triangular(self._U.T, new_rows[:, :k].T, lower=True).T
            self._L = bkd.concatenate([self._L, l_new], axis=0)
        new_order = bkd.arange(
            nold, nold + int(new_rows.shape[0]), dtype=bkd.index_dtype()
        )
        self._order = bkd.concatenate([self._order, new_order])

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
