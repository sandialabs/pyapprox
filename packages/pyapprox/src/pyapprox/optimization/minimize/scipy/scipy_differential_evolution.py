"""SciPy's differential evolution over a formulation's points."""

import warnings
from typing import Any, Dict, Generic, Literal, Optional, Tuple, TypeVar, Union

from scipy.optimize import differential_evolution

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    StopTestProtocol,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.point_adapters import (
    ScipyValue,
    check_start_in_box,
    scipy_outcome,
    scipy_run_callback,
    scipy_search_bounds,
)
from pyapprox.optimization.minimize.scipy.run_protocols import (
    NumpyCoordinatesProtocol,
    ScipyConstraint,
)
from pyapprox.optimization.minimize.scipy.scipy_constraint_factory import (
    convert_constraints,
)
from pyapprox.util.backends.protocols import Array

M = TypeVar("M")

StrategyType = Literal[
    "best1bin",
    "best1exp",
    "rand1exp",
    "randtobest1exp",
    "currenttobest1exp",
    "best2exp",
    "rand2exp",
    "randtobest1bin",
    "currenttobest1bin",
    "best2bin",
    "rand2bin",
    "rand1bin",
]
"""The mutation strategies SciPy's differential evolution names."""


class ScipyDifferentialEvolution(Generic[Array]):
    """Differential evolution, a derivative-free global method, for
    objectives with bounds and linear or nonlinear constraints.

    It searches a finite box: the formulation's bounds, intersected with
    ``search_box`` when given (see
    :func:`~pyapprox.optimization.minimize.scipy.point_adapters.scipy_search_bounds`).
    The start joins the initial population. Each candidate opens one
    value-only point. The result's success is SciPy's: a run that stops
    at ``maxiter`` reports failure and still returns its best member, the
    usual case for a global stage followed by a local one. Differential
    evolution cannot start from given multipliers and reports none.

    The design space is backend columns, as today's constraints are
    backend-array functions.

    Parameters
    ----------
    coordinates : NumpyCoordinatesProtocol
        The NumPy map of the design space.
    search_box : Array, optional
        Shape ``(nvars, 2)``: the box searched within the formulation's
        bounds. Needed when a bound is infinite.
    strategy, maxiter, popsize, tol, atol, mutation, recombination, polish :
    optional
        SciPy's options of the same names; SciPy's defaults when None
        (SciPy polishes the best member with a local method by default).
    seed : int, optional
        SciPy's ``seed``, which draws the population from a legacy
        ``RandomState`` stream.
    """

    def __init__(
        self,
        coordinates: NumpyCoordinatesProtocol[Array, Array],
        *,
        search_box: Optional[Array] = None,
        strategy: Optional[StrategyType] = None,
        maxiter: Optional[int] = None,
        popsize: Optional[int] = None,
        tol: Optional[float] = None,
        atol: Optional[float] = None,
        mutation: Optional[Union[float, Tuple[float, float]]] = None,
        recombination: Optional[float] = None,
        polish: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not isinstance(coordinates, NumpyCoordinatesProtocol):
            raise TypeError(
                "coordinates must satisfy NumpyCoordinatesProtocol, got "
                f"{type(coordinates).__name__}"
            )
        self._coordinates, self._search_box = coordinates, search_box
        options = {
            "strategy": strategy,
            "maxiter": maxiter,
            "popsize": popsize,
            "tol": tol,
            "atol": atol,
            "mutation": mutation,
            "recombination": recombination,
            "polish": polish,
            "seed": seed,
        }
        self._options: Dict[str, Any] = {
            key: value for key, value in options.items() if value is not None
        }

    def minimize(
        self,
        formulation: Formulation[Array, Array, ScipyConstraint[Array]],
        start: Iterate[Array, M],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> OptimizerResult[Array]:
        """Minimize from ``start``; starting multipliers are ignored, with
        a warning. ``nit`` counts generations; ``stop`` can end the run
        after any generation.

        Raises
        ------
        ValueError
            If the box searched is infinite or empty, a bound is inverted,
            ``start`` does not fit the formulation or lies outside the box.
        TypeError
            If a constraint is neither linear nor nonlinear.
        """
        formulation.check_start(start)
        if start.multipliers is not None:
            warnings.warn(
                "differential evolution cannot start from given multipliers; "
                "they are ignored",
                UserWarning,
                stacklevel=2,
            )
        coordinates = self._coordinates
        box = scipy_search_bounds(formulation, coordinates, self._search_box)
        x0 = coordinates.to_numpy(start.x)
        check_start_in_box(x0, box)
        run_callback = scipy_run_callback(callback, stop, coordinates)
        result = differential_evolution(
            ScipyValue(formulation.objective, coordinates),
            box,
            x0=x0,
            constraints=convert_constraints(formulation.constraints),
            callback=run_callback,
            **self._options,
        )
        success, message = scipy_outcome(result, run_callback)
        return OptimizerResult(
            coordinates.from_numpy(result.x),
            float(result.fun),
            success,
            message,
            int(result.nit),
        )
