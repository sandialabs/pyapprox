"""ROL vectors holding backend columns."""

import math
from typing import Generic

import numpy as np
from numpy.typing import NDArray

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol import ROL
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err


class BackendRolVector(pyrol.Vector, Generic[Array]):
    """A ROL vector holding one backend column of shape ``(n, 1)``.

    ROL runs its linear algebra through these methods, so the iterate stays
    a backend array of the column's dtype on its device. Every operation
    replaces the held column with a new array and never writes into it, so
    a column handed out by :meth:`column` never changes afterwards. The
    elementwise operations ROL uses for bounds (``applyUnary``,
    ``applyBinary``, ``reduce``) run ROL's own C++ function over a host
    double copy of the column, with ROL's exact C++ semantics, and the
    result returns as a new column. Not differentiable through: ROL works
    in floats.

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

    # ROL's elementwise functions (its Bounds helpers among them, with
    # hidden per-call parameters such as a bound offset) reach Python only
    # as the opaque bases UnaryFunction, BinaryFunction and ReductionOp, so
    # Python cannot apply them as backend array operations. Instead the
    # column crosses one boundary to a C++ StdVector, ROL applies its
    # function there, and a copy of the result comes back as a new column.
    # If pyrol bound ROL's Bounds helper functions and gave the elementwise
    # types accessors for their parameters, each function could map to one
    # backend array operation, with no host copy, keeping the data on its
    # device.
    def _host(self, column: Array) -> ROL.StdVector_double_double_t:
        # StdVector holds C++ doubles whatever the column's dtype.
        values: NDArray[np.float64] = np.ascontiguousarray(
            self._bkd.to_numpy(column)[:, 0], dtype=np.float64
        )
        return ROL.StdVector_double_double_t(values)

    def _from_host(self, host: ROL.StdVector_double_double_t) -> Array:
        # getVector views the C++ memory, so copy before handing it out. The
        # result takes the column's dtype: asarray keeps a NumPy array's own
        # float64, which a single-precision or MPS backend cannot hold.
        values: NDArray[np.float64] = np.array(host.getVector(), dtype=np.float64)
        return self._bkd.asarray(values[:, None], dtype=self._column.dtype)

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

    def reduce(self, op: ROL.Elementwise.ReductionOp_double_t) -> float:
        """Reduce the entries with ROL's C++ reduction ``op``.

        Runs in ROL's C++ on a host double copy, so it has ROL's semantics
        exactly (its maximum starts from the smallest positive double and
        both minimum and maximum skip NaN) and is not differentiable
        through.
        """
        return float(self._host(self._column).reduce(op))

    def applyUnary(self, op: ROL.Elementwise.UnaryFunction_double_t) -> None:
        """Hold ``op`` applied to each entry, as a new column.

        Runs ROL's C++ ``op`` on a host double copy of the column, so it is
        not differentiable through.
        """
        host = self._host(self._column)
        host.applyUnary(op)
        self._column = self._from_host(host)

    def applyBinary(
        self, op: ROL.Elementwise.BinaryFunction_double_t, other: pyrol.Vector
    ) -> None:
        """Hold ``op(self_i, other_i)`` for each entry, as a new column.

        Runs ROL's C++ ``op`` on host double copies of both columns, so it
        is not differentiable through.

        Raises
        ------
        TypeError
            If ``other`` is not a :class:`BackendRolVector`.
        ValueError
            If the vectors differ in shape.
        """
        x = self._other(other)
        if tuple(x.shape) != tuple(self._column.shape):
            raise ValueError(
                f"vectors differ in shape: {tuple(self._column.shape)} and "
                f"{tuple(x.shape)}"
            )
        host = self._host(self._column)
        host.applyBinary(op, self._host(x))
        self._column = self._from_host(host)
