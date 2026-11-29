"""ROL vectors holding backend columns."""

import functools
import math
import operator
from typing import Generic, List, Protocol

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol import ROL
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err


class _UnaryFunction(Protocol):
    """ROL's elementwise function of one entry."""

    def apply(self, x: float) -> float: ...


class _BinaryFunction(Protocol):
    """ROL's elementwise function of two entries."""

    def apply(self, x: float, y: float) -> float: ...


class _ReductionOp(Protocol):
    """ROL's reduction over the entries."""

    def reductionType(self) -> ROL.Elementwise.EReductionType: ...


class BackendRolVector(pyrol.Vector, Generic[Array]):
    """A ROL vector holding one backend column of shape ``(n, 1)``.

    ROL runs its linear algebra through these methods, so the iterate stays
    a backend array of the column's dtype on its device, and nothing is
    converted to NumPy. Every operation replaces the held column with a new
    array and never writes into it, so a column handed out by
    :meth:`column` never changes afterwards. The elementwise operations ROL
    uses for bounds (``applyUnary``, ``applyBinary``, ``reduce``) apply
    ROL's scalar functions one entry at a time, as pyrol's own NumPy
    vector does. Not differentiable through: ROL works in floats.

    Parameters
    ----------
    column : Array
        The vector. Shape: ``(n, 1)``.
    bkd : Backend
        The backend of ``column``.

    Raises
    ------
    ValueError
        If ``column`` is not of shape ``(n, 1)``.
    """

    def __init__(self, column: Array, bkd: Backend[Array]) -> None:
        super().__init__()
        self._bkd = bkd
        self._column = self._checked(column)

    @staticmethod
    def _checked(column: Array) -> Array:
        if column.ndim != 2 or column.shape[1] != 1:
            raise ValueError(
                f"column must have shape (n, 1), got {tuple(column.shape)}"
            )
        return column

    def _other(self, vector: pyrol.Vector) -> Array:
        if not isinstance(vector, BackendRolVector):
            raise TypeError(f"expected a BackendRolVector, got {type(vector).__name__}")
        column: Array = vector.column()
        return column

    def _entries(self) -> List[float]:
        bkd, column = self._bkd, self._column
        return [bkd.to_float(column[i, 0]) for i in range(column.shape[0])]

    def _from_entries(self, entries: List[float]) -> Array:
        return self._bkd.asarray([[e] for e in entries], dtype=self._column.dtype)

    def column(self) -> Array:
        """The vector. Shape: ``(n, 1)``."""
        return self._column

    def set_column(self, column: Array) -> None:
        """Hold ``column`` from now on.

        Raises
        ------
        ValueError
            If ``column``'s shape differs from the held column's.
        """
        if tuple(column.shape) != tuple(self._column.shape):
            raise ValueError(
                f"column must have shape {tuple(self._column.shape)}, "
                f"got {tuple(column.shape)}"
            )
        self._column = column

    def plus(self, b: pyrol.Vector) -> None:
        self._column = self._column + self._other(b)

    def scale(self, alpha: float) -> None:
        self._column = self._column * alpha

    def axpy(self, alpha: float, b: pyrol.Vector) -> None:
        self._column = self._column + alpha * self._other(b)

    def dot(self, b: pyrol.Vector) -> float:
        return self._bkd.to_float(self._bkd.sum(self._column * self._other(b)))

    def norm(self) -> float:
        return math.sqrt(self.dot(self))

    def zero(self) -> None:
        self._column = self._bkd.zeros_like(self._column)

    def setScalar(self, value: float) -> None:
        self._column = self._bkd.full_like(self._column, value)

    def clone(self) -> "BackendRolVector[Array]":
        return BackendRolVector(self._bkd.zeros_like(self._column), self._bkd)

    def basis(self, i: int) -> "BackendRolVector[Array]":
        bkd = self._bkd
        unit = bkd.index_update(bkd.zeros_like(self._column), (i, 0), 1.0)
        return BackendRolVector(unit, bkd)

    def dimension(self) -> int:
        return int(self._column.shape[0])

    def reduce(self, op: _ReductionOp) -> float:
        bkd, column = self._bkd, self._column
        kind = op.reductionType()
        if kind == ROL.Elementwise.REDUCE_MIN:
            return bkd.to_float(bkd.min(column))
        if kind == ROL.Elementwise.REDUCE_MAX:
            return bkd.to_float(bkd.max(column))
        if kind == ROL.Elementwise.REDUCE_SUM:
            return bkd.to_float(bkd.sum(column))
        if kind == ROL.Elementwise.REDUCE_AND:
            return 1.0 if all(e != 0.0 for e in self._entries()) else 0.0
        if kind == ROL.Elementwise.REDUCE_BOR:
            return float(functools.reduce(operator.or_, map(int, self._entries()), 0))
        raise NotImplementedError(f"unknown ROL reduction {kind}")

    def applyUnary(self, op: _UnaryFunction) -> None:
        self._column = self._from_entries([op.apply(e) for e in self._entries()])

    def applyBinary(self, op: _BinaryFunction, other: pyrol.Vector) -> None:
        x = self._other(other)
        if tuple(x.shape) != tuple(self._column.shape):
            raise ValueError(
                f"vectors differ in shape: {tuple(self._column.shape)} and "
                f"{tuple(x.shape)}"
            )
        bkd = self._bkd
        others = [bkd.to_float(x[i, 0]) for i in range(x.shape[0])]
        self._column = self._from_entries(
            [op.apply(a, b) for a, b in zip(self._entries(), others)]
        )
