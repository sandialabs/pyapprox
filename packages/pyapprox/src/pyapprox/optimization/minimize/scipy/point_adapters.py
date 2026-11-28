"""What SciPy calls: methods of small classes over a formulation's points.

Each follows SciPy's documented calling contract: with ``jac=True``,
``fun`` returns the value and the gradient together, so one point opened
per call serves both; trust-constr's ``hess(x)`` returns an operator whose
products share one point at ``x``. Nothing compares iterates.
"""

from typing import Generic, Tuple, TypeVar, Union

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, OptimizeResult
from scipy.sparse.linalg import LinearOperator

from pyapprox.functions.needs import Needs
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
)
from pyapprox.optimization.minimize.scipy.run_protocols import (
    NumpyCoordinatesProtocol,
)
from pyapprox.optimization.point_hessian import PointHessian
from pyapprox.optimization.points import PointObjectiveProtocol

V = TypeVar("V")
A = TypeVar("A")
C = TypeVar("C")

_VALUE = Needs()
_VALUE_GRADIENT = Needs(gradient=True)


class ScipyValueAndGradient(Generic[V, A]):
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


class ScipyHessianProduct(Generic[V, A]):
    """The ``matvec`` of SciPy's operator: NumPy vectors through a
    ``PointHessian``."""

    def __init__(
        self,
        hessian: PointHessian[V, A],
        coordinates: NumpyCoordinatesProtocol[V, A],
    ) -> None:
        self._hessian, self._coordinates = hessian, coordinates

    def matvec(self, vec: NDArray[np.float64]) -> NDArray[np.float64]:
        coordinates = self._coordinates
        product = self._hessian.apply(coordinates.from_numpy(np.ravel(vec)))
        return coordinates.to_numpy(product)


class ScipyHessian(Generic[V, A]):
    """trust-constr's ``hess(x)``: an operator per iterate, its products
    sharing one ``PointHessian`` there."""

    def __init__(
        self,
        objective: PointObjectiveProtocol[V, A],
        coordinates: NumpyCoordinatesProtocol[V, A],
    ) -> None:
        self._objective, self._coordinates = objective, coordinates

    def __call__(self, x: NDArray[np.float64]) -> LinearOperator:
        coordinates = self._coordinates
        hessian = PointHessian(self._objective, coordinates.from_numpy(x))
        product = ScipyHessianProduct(hessian, coordinates)
        nvars = x.shape[0]
        # A Hessian is symmetric, so its transpose product is the product.
        return LinearOperator(
            (nvars, nvars),
            matvec=product.matvec,
            rmatvec=product.matvec,
            dtype=np.float64,
        )


class ScipyIntermediateResultCallback(Generic[V, A]):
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


class ScipyIterateCallback(Generic[V, A]):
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
    formulation: Formulation[V, A, C],
    coordinates: NumpyCoordinatesProtocol[V, A],
    keep_feasible: bool = False,
) -> Bounds:
    """The formulation's bounds as SciPy ``Bounds``, infinite when there
    are none; ``keep_feasible`` as SciPy's option of that name.

    Raises
    ------
    ValueError
        If a lower bound exceeds its upper bound.
    """
    space = formulation.objective.space()
    bounds = formulation.bounds
    if bounds is None:
        nvars = space.descriptor().size
        return Bounds(
            np.full(nvars, -np.inf), np.full(nvars, np.inf), keep_feasible=keep_feasible
        )
    lower = coordinates.to_numpy(space.column(bounds, 0))
    upper = coordinates.to_numpy(space.column(bounds, 1))
    if np.any(lower > upper):
        raise ValueError("a lower bound exceeds its upper bound")
    return Bounds(lower, upper, keep_feasible=keep_feasible)
