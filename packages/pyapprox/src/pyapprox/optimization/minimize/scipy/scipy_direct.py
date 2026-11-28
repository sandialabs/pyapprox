"""SciPy's DIRECT over a formulation's points."""

from typing import Any, Dict, Generic, Optional, TypeVar

from scipy.optimize import direct

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import IterationCallbackProtocol
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.point_adapters import (
    ScipyIterateCallback,
    ScipyValue,
    scipy_search_bounds,
)
from pyapprox.optimization.minimize.scipy.run_protocols import (
    NumpyCoordinatesProtocol,
)

V = TypeVar("V")
A = TypeVar("A")
M = TypeVar("M")


class ScipyDirect(Generic[V, A]):
    """DIRECT (dividing rectangles), a deterministic derivative-free
    global method, for objectives with box bounds only.

    It searches a finite box: the formulation's bounds, intersected with
    ``search_box`` when given (see
    :func:`~pyapprox.optimization.minimize.scipy.point_adapters.scipy_search_bounds`).
    DIRECT samples the box's own points and takes no start: the start is
    checked against the formulation and otherwise unused. Each sample
    opens one value-only point. Holds only options, so one instance serves
    any number of runs.

    Parameters
    ----------
    coordinates : NumpyCoordinatesProtocol
        The NumPy map of the design space.
    search_box : V, optional
        A block of two columns of the design space (lower, upper): the box
        searched within the formulation's bounds. Needed when a bound is
        infinite.
    eps, maxfun, maxiter, locally_biased, f_min, f_min_rtol, vol_tol, len_tol :
    optional
        SciPy's options of the same names; SciPy's defaults when None.
    """

    def __init__(
        self,
        coordinates: NumpyCoordinatesProtocol[V, A],
        *,
        search_box: Optional[V] = None,
        eps: Optional[float] = None,
        maxfun: Optional[int] = None,
        maxiter: Optional[int] = None,
        locally_biased: Optional[bool] = None,
        f_min: Optional[float] = None,
        f_min_rtol: Optional[float] = None,
        vol_tol: Optional[float] = None,
        len_tol: Optional[float] = None,
    ) -> None:
        if not isinstance(coordinates, NumpyCoordinatesProtocol):
            raise TypeError(
                "coordinates must satisfy NumpyCoordinatesProtocol, got "
                f"{type(coordinates).__name__}"
            )
        self._coordinates, self._search_box = coordinates, search_box
        options = {
            "eps": eps,
            "maxfun": maxfun,
            "maxiter": maxiter,
            "locally_biased": locally_biased,
            "f_min": f_min,
            "f_min_rtol": f_min_rtol,
            "vol_tol": vol_tol,
            "len_tol": len_tol,
        }
        self._options: Dict[str, Any] = {
            key: value for key, value in options.items() if value is not None
        }

    def minimize(
        self,
        formulation: Formulation[V, A],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
    ) -> OptimizerResult[V]:
        """Minimize over the box searched; ``start`` is not used.

        Raises
        ------
        ValueError
            If ``formulation`` has constraints, the box searched is
            infinite or empty, a bound is inverted, or ``start`` does not
            fit the formulation.
        """
        # The signature takes only unconstrained formulations, so mypy
        # refuses constraints; this refuses them from untyped callers.
        if formulation.constraints:
            raise ValueError(
                "DIRECT handles box bounds only; the formulation has "
                f"{len(formulation.constraints)} constraints"
            )
        formulation.check_start(start)
        coordinates = self._coordinates
        result = direct(
            ScipyValue(formulation.objective, coordinates),
            scipy_search_bounds(formulation, coordinates, self._search_box),
            callback=(
                None
                if callback is None
                else ScipyIterateCallback(callback, coordinates)
            ),
            **self._options,
        )
        return OptimizerResult(
            coordinates.from_numpy(result.x),
            float(result.fun),
            bool(result.success),
            str(result.message),
            int(result.nit),
        )
