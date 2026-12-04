"""The host side of ``Backend.host_call``, shared by the backends."""

import inspect
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

HostFunction = Callable[..., NDArray[Any]]


def check_host_function(fn: Callable[..., Any]) -> None:
    """Check that ``Backend.host_call`` was given a NumPy ufunc, a
    module-level function or a staticmethod.

    Parameters
    ----------
    fn : Callable[..., Any]
        The host function.

    Raises
    ------
    TypeError
        If ``fn`` is a lambda, a local function, a bound method, a
        ``functools.partial`` or any other callable object. Each is
        usually a new object per call, and a backend that wraps the
        function as an operator of its own (torch) would define a new
        operator on every call.
    """
    if isinstance(fn, np.ufunc):
        return
    qualname = getattr(fn, "__qualname__", "")
    if (
        not inspect.isfunction(fn)
        or fn.__name__ == "<lambda>"
        or "<locals>" in qualname
    ):
        raise TypeError(
            f"host_call needs a NumPy ufunc, a module-level function or a "
            f"staticmethod, got {fn!r}; pass what changes as array "
            f"arguments instead of capturing it in a lambda, local "
            f"function, bound method or partial"
        )


def evaluate_on_host(fn: HostFunction, arrays: Sequence[NDArray[Any]]) -> NDArray[Any]:
    """``fn`` applied to NumPy ``arrays``, checked to be elementwise.

    Parameters
    ----------
    fn : HostFunction
        Elementwise over its broadcast arguments.
    arrays : Sequence[NDArray[Any]]
        The arguments.

    Returns
    -------
    NDArray[Any]
        The result, of the arguments' broadcast shape, in their promoted
        dtype.

    Raises
    ------
    ValueError
        If the result does not have the broadcast shape.
    """
    shape = np.broadcast_shapes(*(array.shape for array in arrays))
    result = np.asarray(fn(*arrays), dtype=np.result_type(*arrays))
    if result.shape != shape:
        raise ValueError(
            f"host_call needs an elementwise function: its result has shape "
            f"{result.shape}, the arguments broadcast to {shape}"
        )
    return result
