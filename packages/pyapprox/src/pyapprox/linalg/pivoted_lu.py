"""Incremental LU factorization with partial (row) pivoting.

Partial pivoting takes, at step ``j``, the row with the largest remaining
entry of column ``j``. On a candidates-by-basis matrix that is the greedy
(discrete Leja) choice of candidate points, and the first ``k`` pivots
depend only on the first ``k`` columns.

:class:`PivotedLUFactorizer` keeps the factorization as a state that can be
advanced (``update``), extended (``add_rows``, ``add_columns``) and
rescaled (``rescale_rows``). It is left-looking and blocked: the next panel
of columns is reduced against the pivots found so far with one triangular
solve and one product, then factored by the backend's ``lu_factor``
(LAPACK ``getrf`` on every backend), so the work is in BLAS-3 calls rather
than one rank-1 update per pivot. Because only columns of the original
matrix are ever read, the matrix can be a
:class:`ColumnBlockOperatorProtocol` that evaluates columns on demand, and
a truncated factorization never reads the columns it does not need. Every
update is out of place, so the class runs on immutable (JAX) arrays and
keeps Torch graphs. The row order is integer bookkeeping on the host.
"""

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
    scale : Array
        Row scale. Shape: (nrows,).
    """

    def __init__(
        self, operator: ColumnBlockOperatorProtocol[Array], scale: Array
    ) -> None:
        if int(scale.shape[0]) != operator.nrows():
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
        return self._scale[:, None] * self._operator.columns(start, stop)

    def row_scaled(self, scale: Array) -> "RowScaledColumnOperator[Array]":
        """Return the operator with its rows further scaled by ``scale``."""
        return RowScaledColumnOperator(self._operator, self._scale * scale)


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


class PivotedLUFactorizer(Generic[Array]):
    """Incremental, left-looking, blocked LU with partial pivoting.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend; its ``lu_factor`` must accept tall matrices
        (NumPy, Torch and JAX do).
    matrix : Array or ColumnBlockOperatorProtocol[Array]
        Matrix to factorize, shape (nrows, ncols), stored, or an operator
        evaluating its columns on demand. ``add_rows`` and ``add_columns``
        need a stored matrix.
    tol : float
        Pivots of magnitude below this stop the factorization.
    init_pivots : Array, optional
        Row indices to pivot on first, in order, before the magnitude rule.

    Examples
    --------
    >>> from pyapprox.util.backends.numpy import NumpyBkd
    >>> bkd = NumpyBkd()
    >>> A = bkd.asarray([[4.0, 3.0], [6.0, 3.0]])
    >>> factorizer = PivotedLUFactorizer(bkd, A)
    >>> L, U = factorizer.factorize(2)
    """

    #: Rows of a leaf block in the recursive factorization of forced pivots.
    _LEAF = 32

    def __init__(
        self,
        bkd: Backend[Array],
        matrix: Union[Array, ColumnBlockOperatorProtocol[Array]],
        tol: float = 1e-14,
        init_pivots: Optional[Array] = None,
    ) -> None:
        self._bkd = bkd
        self._operator: ColumnBlockOperatorProtocol[Array]
        if isinstance(matrix, ColumnBlockOperatorProtocol):
            self._operator = matrix
        else:
            self._operator = DenseColumnBlockOperator(matrix, bkd)
        self._tol = tol
        self._init_pivots = init_pivots
        self._reset()

    def _reset(self) -> None:
        self._order: List[int] = list(range(self._operator.nrows()))
        # L: (nrows, k) unit lower trapezoidal, rows in pivot order.
        # U: (k, k) upper triangular.
        self._L: Optional[Array] = None
        self._U: Optional[Array] = None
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
        bkd = self._bkd
        return bkd.asarray(self._order[: self.npivots()], dtype=bkd.index_dtype())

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
            self._init_pivots = init_pivots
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
        cols = self._operator.columns(k, k + width)
        cols = cols[bkd.asarray(self._order, dtype=bkd.index_dtype())]
        if self._L is None:
            return cols, None
        u12 = bkd.solve_triangular(
            self._L[:k], cols[:k], lower=True, unit_diagonal=True
        )
        return cols[k:] - self._L[k:] @ u12, u12

    def _first_small_pivot(self, upper: Array) -> int:
        """Return the number of leading diagonal entries at or above the
        tolerance, recording the termination if one is below it."""
        bkd = self._bkd
        diag = bkd.abs(bkd.diag(upper))
        for ii in range(int(diag.shape[0])):
            value = bkd.to_float(diag[ii])
            if value < self._tol:
                self._termination_flag = 1
                self._termination_msg = (
                    f"pivot {value:.2e} is too small. Stopping factorization."
                )
                return ii
        return int(diag.shape[0])

    def _advance(self, width: int, forced: bool) -> bool:
        bkd = self._bkd
        k = self.npivots()
        schur, u12 = self._reduced_panel(width)
        nrest = int(schur.shape[0])
        width = min(width, nrest)
        if forced:
            if self._init_pivots is None:
                raise ValueError("forced pivots need init_pivots")
            rest = self._order[k:]
            position = {row: ii for ii, row in enumerate(rest)}
            local = [
                position[bkd.to_int(self._init_pivots[ii])]
                for ii in range(k, k + width)
            ]
            chosen = set(local)
            perm = local + [ii for ii in range(nrest) if ii not in chosen]
            schur = schur[bkd.asarray(perm, dtype=bkd.index_dtype())]
            lower, upper = self._lu_nopivot(schur[:width])
            good = self._first_small_pivot(upper)
            if good == width and nrest > width:
                l21 = bkd.solve_triangular(upper.T, schur[width:].T, lower=True).T
                lower = bkd.concatenate([lower, l21], axis=0)
        else:
            lu, swaps = bkd.lu_factor(schur[:, :width])
            perm = _swaps_to_order(
                [bkd.to_int(swaps[ii]) for ii in range(width)], nrest
            )
            upper = bkd.triu(lu[:width])
            lower = bkd.tril(lu, k=-1) + bkd.eye(nrest, width, dtype=lu.dtype)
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

    def _lu_nopivot(self, block: Array) -> Tuple[Array, Array]:
        """Unit-lower ``L`` and upper ``U`` with ``block = L U``, no pivoting.

        Recursive halving: one triangular solve per off-diagonal block and
        one product for the Schur complement per level; a short loop only
        on leaf blocks. A zero leaf pivot is replaced by one so the loop can
        finish; the zero stays on the diagonal of ``U`` and stops the
        factorization through the tolerance check.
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
                if bkd.to_float(bkd.abs(pivot)) == 0.0:
                    pivot = pivot + 1.0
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

    def _commit(
        self, perm: List[int], lpanel: Array, upanel: Array, u12: Optional[Array]
    ) -> None:
        bkd = self._bkd
        k = self.npivots()
        width = int(upanel.shape[0])
        rest = self._order[k:]
        self._order = self._order[:k] + [rest[ii] for ii in perm]
        if self._L is None or self._U is None or u12 is None:
            self._L, self._U = lpanel, upanel
            return
        index = bkd.asarray(perm, dtype=bkd.index_dtype())
        lold = bkd.concatenate([self._L[:k], self._L[k:][index]], axis=0)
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
    def _dense(self) -> DenseColumnBlockOperator[Array]:
        if not isinstance(self._operator, DenseColumnBlockOperator):
            raise TypeError(
                f"{type(self._operator).__name__} cannot be extended; factorize a "
                "stored matrix, or an operator that already has the new rows "
                "or columns"
            )
        return self._operator

    def add_columns(self, new_cols: Array) -> None:
        """Append columns (nrows, nnew); they are read when pivots reach them."""
        operator = self._dense()
        if int(new_cols.shape[0]) != operator.nrows():
            raise ValueError("new_cols has the wrong number of rows")
        self._operator = operator.with_columns(new_cols)

    def add_rows(self, new_rows: Array) -> None:
        """Append candidate rows (nnew, ncols)."""
        bkd = self._bkd
        operator = self._dense()
        if int(new_rows.shape[1]) != operator.ncols():
            raise ValueError("new_rows has the wrong number of columns")
        nold = operator.nrows()
        self._operator = operator.with_rows(new_rows)
        if self._L is not None and self._U is not None:
            k = self.npivots()
            # l_new U = new_rows[:, :k]  <=>  U^T l_new^T = new_rows[:, :k]^T
            l_new = bkd.solve_triangular(self._U.T, new_rows[:, :k].T, lower=True).T
            self._L = bkd.concatenate([self._L, l_new], axis=0)
        self._order = self._order + list(range(nold, nold + int(new_rows.shape[0])))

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
        operator = self._operator
        if isinstance(operator, (DenseColumnBlockOperator, RowScaledColumnOperator)):
            self._operator = operator.row_scaled(scale)
        else:
            self._operator = RowScaledColumnOperator(operator, scale)
        if self._L is None or self._U is None:
            return
        k = self.npivots()
        ordered = scale[bkd.asarray(self._order, dtype=bkd.index_dtype())]
        self._L = ordered[:, None] * self._L / ordered[None, :k]
        self._U = ordered[:k, None] * self._U

    def __repr__(self) -> str:
        nrows, ncols = self._operator.nrows(), self._operator.ncols()
        if self.npivots() == 0:
            return f"PivotedLUFactorizer(nrows={nrows}, ncols={ncols})"
        return (
            f"PivotedLUFactorizer(nrows={nrows}, ncols={ncols}, "
            f"npivots={self.npivots()}, msg={self.termination_message()})"
        )
