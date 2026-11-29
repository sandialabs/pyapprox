"""ROL's C++ vectors, and the boundary where backend columns cross into
and out of them."""

from typing import Generic, Protocol

import numpy as np
from numpy.typing import NDArray

from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.optional_deps import missing_dependency_message

try:
    from pyrol.pyrol import ROL
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err


class RolVector(Protocol):
    """Any ROL vector, as ROL passes them to an adapter: one the solvers
    gave it or one it built in C++."""

    def dimension(self) -> int: ...


RolStdVector = ROL.StdVector_double_double_t
"""ROL's vector over a ``std::vector<double>``: every vector the solvers
give ROL, and every vector ROL builds from them."""

# pyrol exposes each bound class through a Python subclass of the same name
# (``RolStdVector.__mro__[1]`` is the bound class); the vectors ROL builds in
# C++ (clones, duals, basis vectors) are instances of the bound class only,
# so vectors are recognized by it. A clone's class is that bound class.
_BOUND_STD_VECTOR = type(RolStdVector(np.zeros(1)).clone())


class RolVectors(Generic[Array]):
    """Backend columns of shape ``(n, 1)`` into and out of ROL's C++
    vectors.

    ROL works on its own ``StdVector`` in doubles on the host, so its linear
    algebra and elementwise operations never call back into Python. Columns
    cross only here: into ROL as a contiguous float64 host copy, and out as
    a new backend array of the backend's configured dtype on its device.
    Nothing is differentiable through the crossing; an objective's own
    autodiff, on the columns handed to it, is unaffected.

    Parameters
    ----------
    bkd : Backend
        The backend of the columns.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def bkd(self) -> Backend[Array]:
        """The backend of the columns."""
        return self._bkd

    def _host(self, column: Array) -> NDArray[np.float64]:
        if column.ndim != 2 or column.shape[1] != 1:
            raise ValueError(
                f"column must have shape (n, 1), got {tuple(column.shape)}"
            )
        # ROL's vectors hold C++ doubles whatever the backend's dtype.
        return np.ascontiguousarray(self._bkd.to_numpy(column)[:, 0], dtype=np.float64)

    def _std(self, vector: RolVector) -> RolStdVector:
        if not isinstance(vector, _BOUND_STD_VECTOR):
            raise TypeError(f"expected a ROL StdVector, got {type(vector).__name__}")
        return vector

    def vector(self, column: Array) -> RolStdVector:
        """A new ROL vector holding a copy of ``column``.

        Raises
        ------
        ValueError
            If ``column`` is not of shape ``(n, 1)``.
        """
        return RolStdVector(self._host(column))

    def column(self, vector: RolVector) -> Array:
        """A new column holding a copy of ROL's ``vector``. Shape:
        ``(n, 1)``.

        Raises
        ------
        TypeError
            If ``vector`` is not a ROL ``StdVector``.
        """
        # getVector views the C++ memory, which ROL keeps reusing: copy.
        values = np.array(self._std(vector).getVector(), dtype=np.float64)
        # TorchBkd.asarray keeps a NumPy array's dtype, so pass the
        # configured one.
        return self._bkd.asarray(values[:, None], dtype=self._bkd.real_dtype())

    def write(self, vector: RolVector, column: Array) -> None:
        """Write ``column`` into ROL's ``vector``.

        ROL hands its adapters output vectors to fill (a gradient, a
        Hessian product, a constraint value), so this writes into the C++
        buffer in place: the one in-place write, at the library boundary.

        Raises
        ------
        TypeError
            If ``vector`` is not a ROL ``StdVector``.
        ValueError
            If ``column`` is not of shape ``(n, 1)`` with ``n`` the
            vector's dimension.
        """
        std = self._std(vector)
        values = self._host(column)
        if values.shape[0] != std.dimension():
            raise ValueError(
                f"column must have shape ({std.dimension()}, 1), got "
                f"{tuple(column.shape)}"
            )
        np.asarray(std.getVector())[:] = values
