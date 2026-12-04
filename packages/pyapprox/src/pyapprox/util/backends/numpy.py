import functools
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    overload,
)

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, spmatrix
from scipy.sparse.linalg import spsolve

from pyapprox.util.backends.errors import LinAlgError
from pyapprox.util.backends.host import (
    HostFunction,
    check_host_function,
    evaluate_on_host,
)
from pyapprox.util.backends.precision import Precision
from pyapprox.util.backends.protocols import (
    ArrayLike,
    ArrayProtocol,
    Backend,
    IndexLike,
    KernelResult,
)
from pyapprox.util.backends.validation import (
    check_dtype_kind,
    check_index_add_shapes,
    check_jit_kernel,
    check_orderable,
    check_ordered_reduction,
    check_scalar_conversion,
    check_to_bool_shape,
    reduction_axes,
)

# Each floating or complex dtype's (real, complex) pair of its width.
_WIDTHS: Dict[np.dtype[Any], Tuple[Any, Any]] = {
    np.dtype(np.float32): (np.float32, np.complex64),
    np.dtype(np.complex64): (np.float32, np.complex64),
    np.dtype(np.float64): (np.float64, np.complex128),
    np.dtype(np.complex128): (np.float64, np.complex128),
}


def _width_pair(dtype: Any) -> Tuple[Any, Any]:
    pair = _WIDTHS.get(np.dtype(dtype))
    if pair is None:
        raise ValueError(f"needs a floating or complex dtype, got {dtype}")
    return pair


def _swap_rows(
    array: NDArray[Any], first: int, second: NDArray[Any], batch: NDArray[Any]
) -> None:
    """Swap row ``first`` with row ``second[i]`` of each matrix ``i`` of
    the stack, in place, where they differ."""
    moved = second != first
    if not moved.any():
        return
    which, other = batch[moved], second[moved]
    held = array[which, first].copy()
    array[which, first] = array[which, other]
    array[which, other] = held


def _batched_lu_factor(
    stack: NDArray[Any],
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """LU with partial pivoting of every matrix of a ``(k, m, m)`` stack,
    column by column with each step over the whole stack: LAPACK's
    ``getrf`` in its packed form (L below the diagonal, unit diagonal
    implied; U on and above it) and pivots (row ``j`` was swapped with row
    ``pivots[j]``, 0-based), as ``scipy.linalg.lu_factor`` gives one
    matrix at a time. An exactly singular matrix divides by zero, as
    LAPACK does, so its solves are not finite."""
    lu = np.array(stack, copy=True)
    nmats, size = lu.shape[0], lu.shape[1]
    batch = np.arange(nmats)
    pivots = np.empty((nmats, size), dtype=np.int64)
    for j in range(size):
        pivot_rows = j + np.argmax(np.abs(lu[:, j:, j]), axis=1)
        pivots[:, j] = pivot_rows
        _swap_rows(lu, j, pivot_rows, batch)
        lu[:, j + 1 :, j] /= lu[:, j, j, None]
        lu[:, j + 1 :, j + 1 :] -= lu[:, j + 1 :, j, None] * lu[:, j, None, j + 1 :]
    return lu, pivots


def _batched_lu_solve(
    lu: NDArray[Any], pivots: NDArray[Any], rhs: NDArray[Any], transpose: bool
) -> NDArray[Any]:
    """Solve with every matrix of a stack factored by
    :func:`_batched_lu_factor`, ``rhs`` of shape ``(k, m, ncols)``:
    :math:`A = P L U`, so :math:`A x = b` is the row swaps of ``b`` in
    order, then :math:`L` and :math:`U`; :math:`A^\\top x = b` is
    :math:`U^\\top`, then :math:`L^\\top`, then the swaps in reverse."""
    x = np.array(rhs, copy=True)
    nmats, size = lu.shape[0], lu.shape[1]
    batch = np.arange(nmats)
    if not transpose:
        for j in range(size):
            _swap_rows(x, j, pivots[:, j], batch)
        for j in range(size):
            x[:, j + 1 :] -= lu[:, j + 1 :, j, None] * x[:, j, None]
        for j in reversed(range(size)):
            x[:, j] /= lu[:, j, j, None]
            x[:, :j] -= lu[:, :j, j, None] * x[:, j, None]
        return x
    for j in range(size):
        x[:, j] /= lu[:, j, j, None]
        x[:, j + 1 :] -= lu[:, j, j + 1 :, None] * x[:, j, None]
    for j in reversed(range(size)):
        x[:, :j] -= lu[:, j, :j, None] * x[:, j, None]
    for j in reversed(range(size)):
        _swap_rows(x, j, pivots[:, j], batch)
    return x


# Implement the NumPy backend
class NumpyBkd(Backend[NDArray[Any]]):  # Specify NDArray type
    def __init__(
        self,
        *,
        precision: Precision = Precision.DOUBLE,
        device: Optional[str] = None,
    ) -> None:
        """``precision`` sets the real working dtype (float32 or float64)
        and with it the complex one; ``device`` must be ``None`` or
        ``"cpu"``, the only device NumPy runs on."""
        if not isinstance(precision, Precision):
            raise TypeError(
                f"precision must be a Precision, got {type(precision).__name__}"
            )
        if device not in (None, "cpu"):
            raise ValueError(f"NumpyBkd runs on the CPU only, got device={device!r}")
        self._precision = precision
        single = precision is Precision.SINGLE
        self._real_dtype: Any = np.float32 if single else np.float64
        self._complex_dtype: Any = np.complex64 if single else np.complex128

    def _working(self, array: NDArray[Any]) -> NDArray[Any]:
        """``array`` built from Python data: what Python floats and complex
        numbers become (float64, complex128) in the working dtypes."""
        if array.dtype == np.float64:
            return array.astype(self._real_dtype, copy=False)
        if array.dtype == np.complex128:
            return array.astype(self._complex_dtype, copy=False)
        return array

    def jit(
        self,
        kernel: Callable[..., KernelResult],
        static_argnames: Sequence[str] = (),
        dynamic: bool = False,
    ) -> Callable[..., KernelResult]:
        # NumPy has no compiler for array code: the kernel runs as written.
        check_jit_kernel(kernel)
        return functools.partial(kernel, bkd=self)

    @staticmethod
    def dot(Amat: NDArray[Any], Bmat: NDArray[Any]) -> NDArray[Any]:
        # for typing consistancy make sure dot always returns an array
        return np.asarray(np.dot(Amat, Bmat))

    @staticmethod
    def multidot(arrays: List[NDArray[Any]]) -> NDArray[Any]:
        """Compute the dot product of multiple matrices."""
        result: NDArray[Any] = np.linalg.multi_dot(arrays)
        return result

    def eye(
        self, nrows: int, ncols: Optional[int] = None, dtype: Optional[Any] = None
    ) -> NDArray[Any]:
        return np.eye(nrows, ncols, dtype=self._real_dtype if dtype is None else dtype)

    @staticmethod
    def inv(matrix: NDArray[Any]) -> NDArray[Any]:
        try:
            return np.linalg.inv(matrix)
        except np.linalg.LinAlgError as err:
            raise LinAlgError(str(err)) from err

    @staticmethod
    def pinv(matrix: NDArray[Any], *, rtol: Optional[float] = None) -> NDArray[Any]:
        if rtol is None:
            rtol = max(matrix.shape[-2:]) * float(np.finfo(matrix.dtype).eps)
        return np.linalg.pinv(matrix, rtol=rtol)

    def asarray(
        self,
        array: ArrayLike,
        dtype: Optional[Any] = None,
    ) -> NDArray[Any]:
        if dtype is not None or hasattr(array, "dtype"):
            # An explicit dtype wins; an existing array keeps its own.
            return np.asarray(array, dtype=dtype)
        return self._working(np.asarray(array))

    def array(
        self,
        array: ArrayLike,
        dtype: Optional[Any] = None,
    ) -> NDArray[Any]:
        if dtype is not None:
            return np.array(array, dtype=dtype)
        result = np.array(array)
        # Precision is normalized and kind kept: real floating becomes the
        # real working dtype, complex the complex one.
        if np.issubdtype(result.dtype, np.floating):
            return result.astype(self._real_dtype, copy=False)
        if np.issubdtype(result.dtype, np.complexfloating):
            return result.astype(self._complex_dtype, copy=False)
        return result

    @staticmethod
    def assert_allclose(
        actual: np.ndarray,
        desired: np.ndarray,
        rtol: float = 1e-7,
        atol: float = 0,
        equal_nan: bool = True,
        err_msg: Optional[str] = None,
    ) -> None:
        np.testing.assert_allclose(
            actual,
            desired,
            rtol,
            atol,
            equal_nan,
            err_msg="" if err_msg is None else err_msg,
            verbose=True,
            strict=True,
        )

    def precision(self) -> Precision:
        return self._precision

    def device(self) -> str:
        return "cpu"

    def __repr__(self) -> str:
        return f"NumpyBkd(precision={self._precision.value}, device=cpu)"

    def __eq__(self, other: object) -> bool:
        return self.is_compatible(other)

    def __hash__(self) -> int:
        return hash((NumpyBkd, self._precision))

    def is_compatible(self, other: object) -> bool:
        return isinstance(other, NumpyBkd) and other.precision() is self._precision

    def replace(
        self, *, precision: Optional[Precision] = None, device: Optional[str] = None
    ) -> "NumpyBkd":
        return NumpyBkd(
            precision=self._precision if precision is None else precision,
            device=device,
        )

    def from_other(self, array: ArrayProtocol, src: Backend[Any]) -> NDArray[Any]:
        if isinstance(array, np.ndarray) and self.is_compatible(src):
            return array
        # Through NumPy, so not differentiable through; precision follows
        # this backend, kind is kept.
        return self.array(src.to_numpy(array))

    def real_dtype(self) -> Any:
        return self._real_dtype

    def complex_dtype(self) -> Any:
        return self._complex_dtype

    def index_dtype(self) -> Any:
        return np.int64

    def eps(self) -> float:
        return float(np.finfo(self._real_dtype).eps)

    def result_type(self, *arrays: NDArray[Any]) -> Any:
        return np.result_type(*arrays)

    def isdtype(self, array: NDArray[Any], kind: str) -> bool:
        check_dtype_kind(kind)
        return bool(np.isdtype(array.dtype, kind))

    def real_dtype_of(self, dtype: Any) -> Any:
        return _width_pair(dtype)[0]

    def complex_dtype_of(self, dtype: Any) -> Any:
        return _width_pair(dtype)[1]

    @staticmethod
    def real(array: NDArray[Any]) -> NDArray[Any]:
        return np.real(array)

    @staticmethod
    def imag(array: NDArray[Any]) -> NDArray[Any]:
        return np.imag(array)

    def double_dtype(self) -> Any:
        return self._real_dtype

    def int64_dtype(self) -> Any:
        return np.int64

    @staticmethod
    def is_integer_dtype(array: NDArray[Any]) -> bool:
        return np.issubdtype(array.dtype, np.integer)

    @staticmethod
    def is_floating_dtype(array: NDArray[Any]) -> bool:
        return np.issubdtype(array.dtype, np.floating)

    @staticmethod
    def tracks_gradient(array: NDArray[Any]) -> bool:
        """Always False: NumPy records no computation graph."""
        return False

    @staticmethod
    def stack(
        arrays: Union[List[NDArray[Any]], Tuple[NDArray[Any], ...]],
        axis: int = 0,
    ) -> NDArray[Any]:
        return np.stack(arrays, axis=axis)

    @staticmethod
    def concatenate(
        arrays: Union[List[NDArray[Any]], Tuple[NDArray[Any], ...]],
        axis: int = 0,
    ) -> NDArray[Any]:
        return np.concatenate(arrays, axis=axis)

    @staticmethod
    def hstack(
        arrays: Union[List[NDArray[Any]], Tuple[NDArray[Any], ...]],
    ) -> NDArray[Any]:
        return np.hstack(arrays)

    @staticmethod
    def vstack(
        arrays: Union[List[NDArray[Any]], Tuple[NDArray[Any], ...]],
    ) -> NDArray[Any]:
        return np.vstack(arrays)

    def linspace(self, start: float, stop: float, num: int) -> NDArray[Any]:
        return np.linspace(start, stop, num, dtype=self._real_dtype)

    def logspace(self, start: float, stop: float, num: int) -> NDArray[Any]:
        return np.logspace(start, stop, num, dtype=self._real_dtype)

    @staticmethod
    def to_numpy(mat: NDArray[Any]) -> NDArray[Any]:
        return mat

    @staticmethod
    def to_float(array: "float | NDArray[Any]") -> float:
        if isinstance(array, (float, int)):
            return float(array)
        check_scalar_conversion("to_float", array.shape, np.iscomplexobj(array))
        return float(array.flat[0])

    @staticmethod
    def to_int(array: "int | NDArray[Any]") -> int:
        if isinstance(array, (float, int)):
            return int(array)
        check_scalar_conversion("to_int", array.shape, np.iscomplexobj(array))
        return int(array.flat[0])

    @staticmethod
    def flatten(array: NDArray[Any]) -> NDArray[Any]:
        return array.flatten()

    @staticmethod
    def squeeze(array: NDArray[Any]) -> NDArray[Any]:
        return np.squeeze(array)

    @staticmethod
    def ravel(array: NDArray[Any]) -> NDArray[Any]:
        return np.ravel(array)

    @staticmethod
    def meshgrid(
        *arrays: NDArray[Any], indexing: Literal["xy", "ij"] = "xy"
    ) -> Tuple[NDArray[Any], ...]:
        return np.meshgrid(*arrays, indexing=indexing)

    @staticmethod
    def reshape(array: NDArray[Any], newshape: Sequence[int]) -> NDArray[Any]:
        return np.reshape(array, newshape)

    @staticmethod
    def transpose(
        array: NDArray[Any],
        axes: Optional[Sequence[int]] = None,
    ) -> NDArray[Any]:
        return np.transpose(array, axes)

    @staticmethod
    def sum(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.sum(array, axis=axis, keepdims=True))
        return np.asarray(np.sum(array, axis=axis))

    @staticmethod
    def cumsum(array: NDArray[Any], axis: Optional[int] = None) -> NDArray[Any]:
        return np.cumsum(array, axis=axis)

    @staticmethod
    def sin(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.sin(array))

    @staticmethod
    def cos(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.cos(array))

    @staticmethod
    def arcsin(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.arcsin(array))

    @staticmethod
    def arccos(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.arccos(array))

    @staticmethod
    def arctan(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.arctan(array))

    @staticmethod
    def arctan2(y: NDArray[Any], x: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = np.arctan2(y, x)
        return result

    @staticmethod
    def sinh(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.sinh(array))

    @staticmethod
    def cosh(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.cosh(array))

    @staticmethod
    def tanh(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.tanh(array))

    @staticmethod
    def arcsinh(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.arcsinh(array))

    @staticmethod
    def arccosh(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.arccosh(array))

    @staticmethod
    def arctanh(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.arctanh(array))

    def full(
        self, shape: Tuple[int, ...], fill_value: float, dtype: Optional[Any] = None
    ) -> NDArray[Any]:
        if dtype is not None:
            return np.full(shape, fill_value, dtype=dtype)
        # The fill value's kind, as Python data: an int fill stays integer.
        return self._working(np.full(shape, fill_value))

    @staticmethod
    def full_like(a: NDArray[Any], fill_value: float) -> NDArray[Any]:
        return np.full_like(a, fill_value)

    def zeros(
        self, shape: Tuple[int, ...], dtype: Optional[Any] = None
    ) -> NDArray[Any]:
        return np.zeros(shape, dtype=self._real_dtype if dtype is None else dtype)

    def ones(self, shape: Tuple[int, ...], dtype: Optional[Any] = None) -> NDArray[Any]:
        return np.ones(shape, dtype=self._real_dtype if dtype is None else dtype)

    def empty(
        self, shape: Tuple[int, ...], dtype: Optional[Any] = None
    ) -> NDArray[Any]:
        return np.empty(shape, dtype=self._real_dtype if dtype is None else dtype)

    def arange(
        self,
        start: Union[int, float],
        /,
        stop: Optional[Union[int, float]] = None,
        step: Union[int, float] = 1,
        *,
        dtype: Optional[Any] = None,
    ) -> NDArray[Any]:
        if stop is None:
            start, stop = 0, start
        if dtype is not None:
            return np.arange(start, stop, step, dtype=dtype)
        # Integer arguments give integers; any float argument the real
        # working dtype.
        return self._working(np.arange(start, stop, step))

    @staticmethod
    def prod(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.prod(array, axis=axis, keepdims=True))
        return np.asarray(np.prod(array, axis=axis))

    @staticmethod
    def any(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.any(array, axis=axis, keepdims=True))
        return np.asarray(np.any(array, axis=axis))

    @staticmethod
    def all(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        if keepdims:
            return np.asarray(np.all(array, axis=axis, keepdims=True))
        return np.asarray(np.all(array, axis=axis))

    @staticmethod
    def to_bool(array: NDArray[Any]) -> bool:
        check_to_bool_shape(array.shape)
        return bool(array.reshape(()))

    @staticmethod
    def log(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.log(array))

    @staticmethod
    def exp(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.exp(array))

    @staticmethod
    def expm1(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.expm1(array))

    @staticmethod
    def log1p(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.log1p(array))

    @staticmethod
    def copy(array: NDArray[Any]) -> NDArray[Any]:
        return array.copy()

    @staticmethod
    def erf(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.erf(array)
        return result

    @staticmethod
    def erfc(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.erfc(array)
        return result

    @staticmethod
    def erfinv(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.erfinv(array)
        return result

    @staticmethod
    def ndtr(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.ndtr(array)
        return result

    @staticmethod
    def log_ndtr(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.log_ndtr(array)
        return result

    @staticmethod
    def ndtri(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.ndtri(array)
        return result

    @staticmethod
    def xlogy(x: NDArray[Any], y: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.xlogy(x, y)
        return result

    @staticmethod
    def stop_gradient(array: NDArray[Any]) -> NDArray[Any]:
        return array

    @staticmethod
    def host_call(fn: HostFunction, *arrays: NDArray[Any]) -> NDArray[Any]:
        check_host_function(fn)
        return evaluate_on_host(fn, arrays)

    @staticmethod
    def equal(a: NDArray[Any], b: "float | int | NDArray[Any]") -> NDArray[Any]:
        result: NDArray[Any] = np.equal(a, b)
        return result

    @staticmethod
    def isfinite(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.isfinite(array))

    @staticmethod
    def nonzero(condition: NDArray[Any]) -> Tuple[NDArray[Any], ...]:
        result: Tuple[NDArray[Any], ...] = np.nonzero(condition)
        return result

    @staticmethod
    def norm(
        array: NDArray[Any],
        ord: Optional[Union[int, float, Literal["fro", "nuc"]]] = None,
        axis: Optional[Union[int, Tuple[int, int]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        return np.asarray(np.linalg.norm(array, ord=ord, axis=axis, keepdims=keepdims))

    @staticmethod
    def sign(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.sign(array))

    @staticmethod
    def abs(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.abs(array))

    @staticmethod
    def conj(array: NDArray[Any]) -> NDArray[Any]:
        # numpy's stubs type the conj ufunc's result as Any.
        result: NDArray[Any] = np.conj(array)
        return result

    @staticmethod
    def round(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = np.round(array)
        return result

    @staticmethod
    def floor(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.floor(array))

    @staticmethod
    def floor_divide(
        array: NDArray[Any], divisor: "int | NDArray[Any]"
    ) -> NDArray[Any]:
        result: NDArray[Any] = np.floor_divide(array, divisor)
        return result

    @staticmethod
    def ceil(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.ceil(array))

    @staticmethod
    def sqrt(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.sqrt(array))

    @staticmethod
    def solve(Amat: NDArray[Any], Bmat: NDArray[Any]) -> NDArray[Any]:
        try:
            return np.linalg.solve(Amat, Bmat)
        except np.linalg.LinAlgError as err:
            raise LinAlgError(str(err)) from err

    @staticmethod
    def solve_sparse(Amat: spmatrix, bvec: NDArray[Any]) -> NDArray[Any]:
        """Solve A @ x = b where A is a scipy sparse matrix.

        b may be a vector (n,) or a dense matrix (n, k); matrix
        right-hand sides use a sparse LU (spsolve requires a sparse
        b for matrix solves).
        """
        from scipy.sparse import issparse as _issparse
        from scipy.sparse.linalg import splu as _splu

        if not _issparse(Amat):
            raise TypeError(
                "solve_sparse requires a scipy sparse matrix,"
                f" got {type(Amat).__name__}."
                " Use solve() for dense matrices."
            )
        A_csc = csc_matrix(Amat) if Amat.format != "csc" else Amat
        result: NDArray[Any] = (
            _splu(A_csc).solve(bvec) if bvec.ndim == 2 else spsolve(A_csc, bvec)
        )
        return result

    @staticmethod
    def flip(
        array: NDArray[Any], axis: Optional[Union[int, Tuple[int, ...]]] = None
    ) -> NDArray[Any]:
        return np.flip(array, axis=axis)

    @staticmethod
    def sort(array: NDArray[Any], axis: int = -1) -> NDArray[Any]:
        check_orderable("sort", np.iscomplexobj(array))
        return np.sort(array, axis=axis, kind="stable")

    @staticmethod
    def quantile(array: NDArray[Any], level: float, axis: int = 0) -> NDArray[Any]:
        # A 0-d array, not the NumPy scalar a 1-D input gives.
        return np.asarray(np.quantile(array, level, axis=axis))

    @staticmethod
    def argsort(array: NDArray[Any], axis: int = -1) -> NDArray[Any]:
        check_orderable("argsort", np.iscomplexobj(array))
        return np.argsort(array, axis=axis, kind="stable")

    @staticmethod
    def searchsorted(
        sorted_array: NDArray[Any],
        values: NDArray[Any],
        side: Literal["left", "right"] = "left",
    ) -> NDArray[Any]:
        result: NDArray[Any] = np.searchsorted(sorted_array, values, side=side)
        return result

    @staticmethod
    def clip(array: NDArray[Any], a_min: Any, a_max: Any) -> NDArray[Any]:
        return np.asarray(np.clip(array, a_min, a_max))

    @staticmethod
    def min(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        check_ordered_reduction(
            "min",
            np.iscomplexobj(array),
            array.shape,
            reduction_axes(array.ndim, axis),
        )
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.min(array, axis=axis, keepdims=True))
        return np.asarray(np.min(array, axis=axis))

    @staticmethod
    def max(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        check_ordered_reduction(
            "max",
            np.iscomplexobj(array),
            array.shape,
            reduction_axes(array.ndim, axis),
        )
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.max(array, axis=axis, keepdims=True))
        return np.asarray(np.max(array, axis=axis))

    @staticmethod
    def logsumexp(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        # A 0-d array, not the NumPy scalar SciPy returns for a full
        # reduction.
        return np.asarray(scipy.special.logsumexp(array, axis=axis, keepdims=keepdims))

    @staticmethod
    def einsum(subscripts: str, *operands: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = np.einsum(subscripts, *operands)
        return result

    @staticmethod
    def moveaxis(
        array: NDArray[Any],
        source: Union[int, tuple[int, ...]],
        destination: Union[int, tuple[int, ...]],
    ) -> NDArray[Any]:
        return np.moveaxis(array, source, destination)

    @staticmethod
    def diag(array: NDArray[Any], k: int = 0) -> NDArray[Any]:
        return np.diag(array, k)

    @staticmethod
    def outer(a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.outer(a, b)

    @staticmethod
    def diff(array: NDArray[Any], n: int = 1, axis: int = -1) -> NDArray[Any]:
        return np.diff(array, n=n, axis=axis)

    @staticmethod
    def allclose(
        array1: NDArray[Any],
        array2: NDArray[Any],
        rtol: float = 1e-05,
        atol: float = 1e-08,
        equal_nan: bool = False,
    ) -> bool:
        return np.allclose(array1, array2, rtol=rtol, atol=atol, equal_nan=equal_nan)

    @staticmethod
    def cholesky(array: NDArray[Any]) -> NDArray[Any]:
        try:
            return np.linalg.cholesky(array)
        except np.linalg.LinAlgError as err:
            raise LinAlgError(str(err)) from err

    @staticmethod
    def solve_triangular(
        matrix: NDArray[Any],
        rhs: NDArray[Any],
        *,
        lower: bool,
        unit_diagonal: bool = False,
    ) -> NDArray[Any]:
        result: NDArray[Any] = scipy.linalg.solve_triangular(
            matrix, rhs, lower=lower, unit_diagonal=unit_diagonal
        )
        return result

    @staticmethod
    def cholesky_solve(
        matrix: NDArray[Any],
        rhs: NDArray[Any],
        lower: bool = True,
    ) -> NDArray[Any]:
        result: NDArray[Any] = scipy.linalg.cho_solve((matrix, lower), rhs)
        return result

    @staticmethod
    def eigvalsh(array: NDArray[Any]) -> NDArray[Any]:
        return np.linalg.eigvalsh(array)

    @staticmethod
    def cond(
        array: NDArray[Any],
        p: Optional[Union[int, float, Literal["fro", "nuc"]]] = None,
    ) -> NDArray[Any]:
        return np.asarray(np.linalg.cond(array, p))

    @staticmethod
    def trace(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.linalg.trace(array))

    @staticmethod
    def atleast_1d(array: NDArray[Any]) -> NDArray[Any]:
        return np.atleast_1d(array)

    @staticmethod
    def atleast_2d(array: NDArray[Any]) -> NDArray[Any]:
        return np.atleast_2d(array)

    @staticmethod
    def tile(array: NDArray[Any], reps: Tuple[int, ...]) -> NDArray[Any]:
        return np.tile(array, reps=reps)

    @staticmethod
    def isnan(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.isnan(array))

    @staticmethod
    def isinf(array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.isinf(array))

    @staticmethod
    def unique(array: NDArray[Any]) -> NDArray[Any]:
        return np.unique(array)

    @staticmethod
    def get_diagonal(
        array: NDArray[Any], offset: int = 0, axis1: int = 0, axis2: int = 1
    ) -> NDArray[Any]:
        return np.diagonal(array, offset, axis1=axis1, axis2=axis2)

    @staticmethod
    def cdist(XA: NDArray[Any], XB: NDArray[Any], p: float = 2.0) -> NDArray[Any]:
        if p == 1.0:
            metric = "cityblock"
        elif p == 2.0:
            metric = "euclidean"
        else:
            raise ValueError("p must be either 1.0 or 2.0")
        result: NDArray[Any] = scipy.spatial.distance.cdist(XA, XB, metric)
        # SciPy computes and returns float64 whatever the inputs; the
        # result takes the inputs' dtype, as on the other backends.
        return result.astype(np.result_type(XA, XB), copy=False)

    @staticmethod
    def tril(array: NDArray[Any], k: int = 0) -> NDArray[Any]:
        return np.tril(array, k)

    @staticmethod
    def triu(array: NDArray[Any], k: int = 0) -> NDArray[Any]:
        return np.triu(array, k)

    @staticmethod
    def kron(a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
        return np.kron(a, b)

    @staticmethod
    def repeat(
        array: NDArray[Any], repeats: int, axis: Optional[int] = None
    ) -> NDArray[Any]:
        return np.repeat(array, repeats, axis=axis)

    @staticmethod
    def eigh(array: NDArray[Any]) -> Tuple[NDArray[Any], NDArray[Any]]:
        result: Tuple[NDArray[Any], NDArray[Any]] = np.linalg.eigh(array)
        return result

    @staticmethod
    def svd(
        array: NDArray[Any], full_matrices: bool = True
    ) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        # unpack: newer stubs return an SVDResult named tuple that mypy
        # does not accept as a plain Tuple
        U, S, Vh = np.linalg.svd(array, compute_uv=True, full_matrices=full_matrices)
        return U, S, Vh

    @staticmethod
    def gammaln(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.gammaln(array)
        return result

    @staticmethod
    def digamma(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = scipy.special.digamma(array)
        return result

    @staticmethod
    def argmin(array: NDArray[Any], axis: Optional[int] = None) -> NDArray[Any]:
        check_ordered_reduction(
            "argmin",
            np.iscomplexobj(array),
            array.shape,
            reduction_axes(array.ndim, axis),
        )
        return np.asarray(np.argmin(array, axis=axis))

    @staticmethod
    def argmax(array: NDArray[Any], axis: Optional[int] = None) -> NDArray[Any]:
        check_ordered_reduction(
            "argmax",
            np.iscomplexobj(array),
            array.shape,
            reduction_axes(array.ndim, axis),
        )
        return np.asarray(np.argmax(array, axis=axis))

    @overload
    @staticmethod
    def where(condition: NDArray[Any]) -> Tuple[NDArray[Any], ...]: ...

    @overload
    @staticmethod
    def where(
        condition: NDArray[Any],
        x: Union[NDArray[Any], float],
        y: Union[NDArray[Any], float],
    ) -> NDArray[Any]: ...

    @staticmethod
    def where(
        condition: NDArray[Any],
        x: Optional[Union[NDArray[Any], float]] = None,
        y: Optional[Union[NDArray[Any], float]] = None,
    ) -> Union[NDArray[Any], Tuple[NDArray[Any], ...]]:
        if x is None:
            indices: Tuple[NDArray[Any], ...] = np.where(condition)
            return indices
        if y is None:
            raise ValueError("Must provide both x and y or neither.")
        return np.where(condition, x, y)

    @staticmethod
    def lstsq(
        a: NDArray[Any],
        b: NDArray[Any],
        rcond: Optional[float] = None,
    ) -> NDArray[Any]:
        if rcond is None:
            # The input dtype's eps, as torch uses: NumPy computes float32
            # in double and would take float64's eps, keeping singular
            # values that are float32 rounding. Equal to NumPy's default
            # for float64.
            rcond = max(a.shape[-2:]) * float(np.finfo(a.dtype).eps)
        result: NDArray[Any] = np.linalg.lstsq(a, b, rcond=rcond)[0]
        return result

    @staticmethod
    def ones_like(array: NDArray[Any], dtype: Optional[Any] = None) -> NDArray[Any]:
        return np.ones_like(array, dtype=dtype)

    @staticmethod
    def zeros_like(array: NDArray[Any], dtype: Optional[Any] = None) -> NDArray[Any]:
        return np.zeros_like(array, dtype=dtype)

    def default_dtype(self) -> Any:
        return self._real_dtype

    @staticmethod
    def slogdet(array: NDArray[Any]) -> Tuple[NDArray[Any], NDArray[Any]]:
        result: Tuple[NDArray[Any], NDArray[Any]] = np.linalg.slogdet(array)
        return result

    @staticmethod
    def det(array: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = np.linalg.det(array)
        return result

    @staticmethod
    def mean(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> NDArray[Any]:
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.mean(array, axis=axis, keepdims=True))
        return np.asarray(np.mean(array, axis=axis))

    @staticmethod
    def var(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
        ddof: int = 0,
    ) -> NDArray[Any]:
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.var(array, axis=axis, keepdims=True, ddof=ddof))
        return np.asarray(np.var(array, axis=axis, ddof=ddof))

    @staticmethod
    def std(
        array: NDArray[Any],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
        ddof: int = 0,
    ) -> NDArray[Any]:
        # keepdims as a literal per branch: the stubs overload on it
        if keepdims:
            return np.asarray(np.std(array, axis=axis, keepdims=True, ddof=ddof))
        return np.asarray(np.std(array, axis=axis, ddof=ddof))

    @staticmethod
    def cov(
        array: NDArray[Any],
        rowvar: bool = True,
        ddof: int = 1,
    ) -> NDArray[Any]:
        # np.cov promotes to at least float64 unless told the dtype; floating
        # and complex input keep theirs, integer input NumPy's promotion.
        inexact = np.issubdtype(array.dtype, np.inexact)
        dtype = array.dtype if inexact else None
        result = np.cov(array, rowvar=rowvar, ddof=ddof, dtype=dtype)
        # Ensure result is always 2D (np.cov returns scalar for 1 variable)
        return np.atleast_2d(np.asarray(result))

    @staticmethod
    def maximum(x1: NDArray[Any], x2: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = np.maximum(x1, x2)
        return result

    @staticmethod
    def minimum(x1: NDArray[Any], x2: NDArray[Any]) -> NDArray[Any]:
        result: NDArray[Any] = np.minimum(x1, x2)
        return result

    @staticmethod
    def qr(
        array: NDArray[Any],
        mode: Literal["reduced", "complete"] = "reduced",
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        result: Tuple[NDArray[Any], NDArray[Any]] = np.linalg.qr(array, mode=mode)
        return result

    @staticmethod
    def split(
        array: NDArray[Any],
        indices_or_sections: NDArray[Any],
        axis: int = 0,
    ) -> List[NDArray[Any]]:
        return np.split(array, indices_or_sections, axis=axis)

    @staticmethod
    def lu(
        array: NDArray[Any],
    ) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Compute LU factorization with partial pivoting.

        Returns P, L, U such that A = P @ L @ U.

        Parameters
        ----------
        array : NDArray
            Matrix to factorize.

        Returns
        -------
        P : NDArray
            Permutation matrix.
        L : NDArray
            Lower triangular matrix with unit diagonal.
        U : NDArray
            Upper triangular matrix.
        """
        result: Tuple[NDArray[Any], NDArray[Any], NDArray[Any]] = scipy.linalg.lu(array)
        return result

    def lu_factor(
        self,
        array: NDArray[Any],
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        if array.ndim == 3:
            # A stack: one pass over the columns for every matrix at once,
            # not a LAPACK call per matrix.
            return _batched_lu_factor(array)
        lu, pivots = scipy.linalg.lu_factor(array)
        # Pivots in the index dtype; SciPy gives LAPACK's int32.
        return lu, pivots.astype(self.index_dtype())

    @staticmethod
    def lu_solve(
        LU: NDArray[Any],
        pivots: NDArray[Any],
        rhs: NDArray[Any],
        transpose: bool = False,
    ) -> NDArray[Any]:
        if LU.ndim == 3:
            return _batched_lu_solve(LU, pivots, rhs, transpose)
        result: NDArray[Any] = scipy.linalg.lu_solve(
            (LU, pivots), rhs, trans=1 if transpose else 0
        )
        return result

    @staticmethod
    def index_update(
        array: NDArray[Any],
        index: IndexLike[NDArray[Any]],
        value: Any,
    ) -> NDArray[Any]:
        """Return a copy of array with array[index] = value.

        This provides a functional interface for array updates that
        is compatible with autograd frameworks.

        Parameters
        ----------
        array : NDArray
            Array to update.
        index : int, slice, index array, or tuple of those
            Any index expression valid in ``array[index] = value``.
        value : Any
            Value to set at index.

        Returns
        -------
        NDArray
            Copy of array with updated value.
        """
        result = array.copy()
        result[index] = value
        return result

    @staticmethod
    def index_add(
        array: NDArray[Any], index: NDArray[Any], values: NDArray[Any]
    ) -> NDArray[Any]:
        """Return a copy of array with ``values[k]`` added at
        ``array[index[k]]`` along the first axis, repeated indices
        accumulating (``np.add.at`` on a copy)."""
        check_index_add_shapes(index.shape, values.shape)
        result = array.copy()
        np.add.at(result, index, values)
        return result

    @staticmethod
    def block(blocks: List[List[NDArray[Any]]]) -> NDArray[Any]:
        """Create a block matrix from nested list of arrays."""
        return np.block(blocks)

    @staticmethod
    def array_type() -> type:
        """Return the array type class for this backend."""
        return np.ndarray

    @staticmethod
    def tril_indices(n: int, k: int = 0) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Return indices for lower-triangular part of an (n, n) array."""
        return np.tril_indices(n, k)
