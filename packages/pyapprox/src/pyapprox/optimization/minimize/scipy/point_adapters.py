"""What SciPy calls: methods of small classes over a formulation's points.

Each follows SciPy's documented calling contract: with ``jac=True``,
``fun`` returns the value and the gradient together, so one point opened
per call serves both. Nothing compares iterates.
"""

from typing import Generic, Tuple, TypeVar, Union

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, OptimizeResult

from pyapprox.functions.needs import Needs
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.minimize.scipy.run_protocols import (
    IterationCallbackProtocol,
    IterationInfo,
    NumpyCoordinatesProtocol,
)
from pyapprox.optimization.points import PointObjectiveProtocol

V = TypeVar("V")
A = TypeVar("A")
C = TypeVar("C")

_VALUE = Needs()
_VALUE_GRADIENT = Needs(gradient=True)


class ValueAndGradient(Generic[V, A]):
    """SciPy's ``fun``: one point per call, giving the value and, when
    the objective has one, the gradient."""

    def __init__(
        self,
        objective: PointObjectiveProtocol[V, A],
        coordinates: NumpyCoordinatesProtocol[V, A],
    ) -> None:
        self._objective, self._coordinates = objective, coordinates
        self._has_gradient = objective.capabilities().gradient

    def has_gradient(self) -> bool:
        """Whether ``__call__`` returns the gradient with the value."""
        return self._has_gradient

    def __call__(
        self, x: NDArray[np.float64]
    ) -> Union[float, Tuple[float, NDArray[np.float64]]]:
        coordinates = self._coordinates
        point = self._objective.at(
            coordinates.from_numpy(x),
            _VALUE_GRADIENT if self._has_gradient else _VALUE,
        )
        value = coordinates.scalar_to_float(point.value())
        if not self._has_gradient:
            return value
        return value, coordinates.to_numpy(point.gradient())


class IntermediateResultCallback(Generic[V, A]):
    """SciPy's ``callback(intermediate_result)``: passes the library's x
    and value on."""

    def __init__(
        self,
        callback: IterationCallbackProtocol[V],
        coordinates: NumpyCoordinatesProtocol[V, A],
    ) -> None:
        self._callback, self._coordinates = callback, coordinates
        self._nit = 0

    def __call__(self, intermediate_result: OptimizeResult) -> None:
        self._nit += 1
        self._callback(
            IterationInfo(
                self._coordinates.from_numpy(np.asarray(intermediate_result.x)),
                self._nit,
                float(intermediate_result.fun),
            )
        )


class IterateCallback(Generic[V, A]):
    """SciPy's ``callback(xk)``, for methods that report only x."""

    def __init__(
        self,
        callback: IterationCallbackProtocol[V],
        coordinates: NumpyCoordinatesProtocol[V, A],
    ) -> None:
        self._callback, self._coordinates = callback, coordinates
        self._nit = 0

    def __call__(self, xk: NDArray[np.float64]) -> None:
        self._nit += 1
        self._callback(
            IterationInfo(self._coordinates.from_numpy(np.asarray(xk)), self._nit, None)
        )


def scipy_bounds(
    formulation: Formulation[V, A, C], coordinates: NumpyCoordinatesProtocol[V, A]
) -> Bounds:
    """The formulation's bounds as SciPy ``Bounds``, infinite when there
    are none.

    Raises
    ------
    ValueError
        If a lower bound exceeds its upper bound.
    """
    space = formulation.objective.space()
    bounds = formulation.bounds
    if bounds is None:
        nvars = space.descriptor().size
        return Bounds(np.full(nvars, -np.inf), np.full(nvars, np.inf))
    lower = coordinates.to_numpy(space.column(bounds, 0))
    upper = coordinates.to_numpy(space.column(bounds, 1))
    if np.any(lower > upper):
        raise ValueError("a lower bound exceeds its upper bound")
    return Bounds(lower, upper)
