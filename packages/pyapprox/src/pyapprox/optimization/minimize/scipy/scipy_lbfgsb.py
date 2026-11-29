"""SciPy's L-BFGS-B over a formulation's points."""

from typing import Any, Dict, Generic, Optional, TypeVar

from scipy.optimize import minimize as scipy_minimize

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    StopTestProtocol,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.point_adapters import (
    ScipyValueAndGradient,
    scipy_bounds,
    scipy_outcome,
    scipy_run_callback,
)
from pyapprox.optimization.minimize.scipy.run_protocols import (
    NumpyCoordinatesProtocol,
)

V = TypeVar("V")
A = TypeVar("A")
M = TypeVar("M")


class ScipyLBFGSB(Generic[V, A]):
    """L-BFGS-B, for objectives with at most box bounds.

    Holds only options, so one instance serves any number of runs.

    Parameters
    ----------
    coordinates : NumpyCoordinatesProtocol
        The NumPy map of the design space.
    maxiter, ftol, gtol : optional
        SciPy's options of the same names; SciPy's defaults when None.
    """

    def __init__(
        self,
        coordinates: NumpyCoordinatesProtocol[V, A],
        *,
        maxiter: Optional[int] = None,
        ftol: Optional[float] = None,
        gtol: Optional[float] = None,
    ) -> None:
        if not isinstance(coordinates, NumpyCoordinatesProtocol):
            raise TypeError(
                "coordinates must satisfy NumpyCoordinatesProtocol, got "
                f"{type(coordinates).__name__}"
            )
        self._coordinates = coordinates
        options = {"maxiter": maxiter, "ftol": ftol, "gtol": gtol}
        self._options: Dict[str, Any] = {
            key: value for key, value in options.items() if value is not None
        }

    def minimize(
        self,
        formulation: Formulation[V, A],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
        stop: Optional[StopTestProtocol[V]] = None,
    ) -> OptimizerResult[V]:
        """Minimize from ``start``; ``stop`` can end the run after any
        iteration.

        Raises
        ------
        ValueError
            If ``formulation`` has constraints, its bounds are inverted, or
            ``start`` does not fit it.
        """
        # The signature takes only unconstrained formulations, so mypy
        # refuses constraints; this refuses them from untyped callers.
        if formulation.constraints:
            raise ValueError(
                "L-BFGS-B handles box bounds only; the formulation has "
                f"{len(formulation.constraints)} constraints"
            )
        formulation.check_start(start)
        coordinates = self._coordinates
        fun = ScipyValueAndGradient(formulation.objective, coordinates)
        run_callback = scipy_run_callback(callback, stop, coordinates)
        result = scipy_minimize(
            fun,
            coordinates.to_numpy(start.x),
            method="L-BFGS-B",
            jac=fun.has_gradient(),
            bounds=scipy_bounds(formulation, coordinates),
            options=self._options,
            callback=run_callback,
        )
        success, message = scipy_outcome(result, run_callback)
        return OptimizerResult(
            coordinates.from_numpy(result.x),
            float(result.fun),
            success,
            message,
            int(result.nit),
        )
