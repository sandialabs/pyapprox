"""What SciPy calls: methods of small classes over a formulation's points.

Each follows SciPy's documented calling contract: with ``jac=True``,
``fun`` returns the value and the gradient together, so one point opened
per call serves both; trust-constr's ``hess(x)`` returns an operator whose
products share one point at ``x``. Nothing compares iterates.
"""

from typing import Generic, Optional, Tuple, TypeVar, Union

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, OptimizeResult
from scipy.sparse.linalg import LinearOperator

from pyapprox.functions.needs import Needs
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
    StopTestProtocol,
    stopped_message,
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


class ScipyValue(Generic[V, A]):
    """``func`` of SciPy's derivative-free methods: one value-only point
    per call."""

    def __init__(
        self,
        objective: PointObjectiveProtocol[V, A],
        coordinates: NumpyCoordinatesProtocol[V, A],
    ) -> None:
        self._objective, self._coordinates = objective, coordinates

    def __call__(self, x: NDArray[np.float64]) -> float:
        coordinates = self._coordinates
        point = self._objective.at(coordinates.from_numpy(x), _VALUE)
        return coordinates.scalar_to_float(point.value())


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
    and value to the callback, then asks the stop test, and ends the run
    by raising ``StopIteration`` (SciPy's documented way for this callback
    signature) when it says stop."""

    def __init__(
        self,
        callback: Optional[IterationCallbackProtocol[V]],
        coordinates: NumpyCoordinatesProtocol[V, A],
        stop: Optional[StopTestProtocol[V]] = None,
    ) -> None:
        self._callback, self._coordinates, self._stop = callback, coordinates, stop
        self._nit = 0
        self._stopped_at: Optional[int] = None

    def stopped_at(self) -> Optional[int]:
        """The iteration after which the stop test ended the run, or None."""
        return self._stopped_at

    def __call__(self, intermediate_result: OptimizeResult) -> None:
        self._nit += 1
        info = IterationInfo(
            self._coordinates.from_numpy(np.asarray(intermediate_result.x)),
            self._nit,
            float(intermediate_result.fun),
        )
        if self._callback is not None:
            self._callback(info)
        if self._stop is not None and self._stop(info):
            self._stopped_at = self._nit
            raise StopIteration


def scipy_run_callback(
    callback: Optional[IterationCallbackProtocol[V]],
    stop: Optional[StopTestProtocol[V]],
    coordinates: NumpyCoordinatesProtocol[V, A],
) -> Optional[ScipyIntermediateResultCallback[V, A]]:
    """SciPy's callback for a run, or None when there is neither a callback
    nor a stop test."""
    if callback is None and stop is None:
        return None
    return ScipyIntermediateResultCallback(callback, coordinates, stop)


def scipy_outcome(
    result: OptimizeResult,
    run_callback: Optional[ScipyIntermediateResultCallback[V, A]],
) -> Tuple[bool, str]:
    """``(success, message)`` of a SciPy run: SciPy's own, unless the stop
    test ended it.

    SciPy's status code and iteration count are appended where it reports
    them. The text names the failure mode, but not whether the solver took
    any step: zero iterations means the first step broke down (often a bad
    derivative), many means it ran and stalled, and those want opposite
    fixes.
    """
    stopped_at = None if run_callback is None else run_callback.stopped_at()
    if stopped_at is not None:
        return False, stopped_message(stopped_at)
    details = [f"{key} {result[key]}" for key in ("status", "nit") if key in result]
    text = str(result.message)
    if details:
        text = f"{text} ({', '.join(details)})"
    return bool(result.success), text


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


def scipy_search_bounds(
    formulation: Formulation[V, A, C],
    coordinates: NumpyCoordinatesProtocol[V, A],
    search_box: Optional[V],
) -> Bounds:
    """The finite box a global method searches: the formulation's bounds
    intersected with ``search_box`` (a block of two columns, lower then
    upper, of the design space), when given.

    The box belongs to the method, not the problem: the formulation keeps
    its own bounds for any run that follows.

    Raises
    ------
    ValueError
        If a lower bound exceeds its upper bound in either, or the box
        searched is infinite in some variable or empty.
    """
    bounds = scipy_bounds(formulation, coordinates)
    lower, upper = np.asarray(bounds.lb), np.asarray(bounds.ub)
    if search_box is not None:
        space = formulation.objective.space()
        ncols = space.ncols(search_box)
        if ncols != 2:
            raise ValueError(
                f"search_box must have two columns (lower, upper), got {ncols}"
            )
        box_lower = coordinates.to_numpy(space.column(search_box, 0))
        box_upper = coordinates.to_numpy(space.column(search_box, 1))
        if np.any(box_lower > box_upper):
            raise ValueError("a lower bound of search_box exceeds its upper bound")
        lower, upper = np.maximum(lower, box_lower), np.minimum(upper, box_upper)
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError(
            "this method searches a finite box, but a bound is infinite; give "
            "search_box to set the box searched"
        )
    if np.any(lower > upper):
        raise ValueError(
            "search_box does not intersect the formulation's bounds in every variable"
        )
    return Bounds(lower, upper)


def check_start_in_box(x: NDArray[np.float64], box: Bounds) -> None:
    """Refuse a start outside the box a global method searches.

    Raises
    ------
    ValueError
        If ``x`` lies outside ``box``.
    """
    if np.any(x < box.lb) or np.any(x > box.ub):
        raise ValueError(
            "the start lies outside the box searched (the formulation's bounds "
            "intersected with search_box)"
        )
