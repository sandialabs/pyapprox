"""SciPy's SLSQP over a formulation's points."""

import warnings
from typing import Any, Dict, Generic, Optional, TypeVar

from scipy.optimize import minimize as scipy_minimize

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import IterationCallbackProtocol
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.point_adapters import (
    ScipyIterateCallback,
    ScipyValueAndGradient,
    scipy_bounds,
)
from pyapprox.optimization.minimize.scipy.run_protocols import (
    NumpyCoordinatesProtocol,
    ScipyConstraint,
)
from pyapprox.optimization.minimize.scipy.slsqp import (
    _convert_constraints_for_slsqp,
)
from pyapprox.util.backends.protocols import Array

M = TypeVar("M")


class ScipySLSQP(Generic[Array]):
    """SLSQP, for objectives with bounds and linear or nonlinear
    constraints.

    Each constraint is evaluated once per iterate (see
    ``_convert_constraints_for_slsqp``). Constraint values and jacobians
    are separate SciPy callables with no shared-iterate contract, so a
    constraint whose value and jacobian share a solve pays it twice.
    SLSQP cannot start from given multipliers and reports none.

    The design space is backend columns, as today's constraints are
    backend-array functions.

    Parameters
    ----------
    coordinates : NumpyCoordinatesProtocol
        The NumPy map of the design space.
    maxiter, ftol : optional
        SciPy's options of the same names; SciPy's defaults when None.
    """

    def __init__(
        self,
        coordinates: NumpyCoordinatesProtocol[Array, Array],
        *,
        maxiter: Optional[int] = None,
        ftol: Optional[float] = None,
    ) -> None:
        if not isinstance(coordinates, NumpyCoordinatesProtocol):
            raise TypeError(
                "coordinates must satisfy NumpyCoordinatesProtocol, got "
                f"{type(coordinates).__name__}"
            )
        self._coordinates = coordinates
        options = {"maxiter": maxiter, "ftol": ftol}
        self._options: Dict[str, Any] = {
            key: value for key, value in options.items() if value is not None
        }

    def minimize(
        self,
        formulation: Formulation[Array, Array, ScipyConstraint[Array]],
        start: Iterate[Array, M],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
    ) -> OptimizerResult[Array]:
        """Minimize from ``start``; starting multipliers are ignored, with
        a warning.

        Raises
        ------
        ValueError
            If the bounds are inverted, ``start`` does not fit the
            formulation, or a constraint has no finite bound.
        TypeError
            If a constraint is neither linear nor nonlinear.
        """
        formulation.check_start(start)
        if start.multipliers is not None:
            warnings.warn(
                "SLSQP cannot start from given multipliers; they are ignored",
                UserWarning,
                stacklevel=2,
            )
        coordinates = self._coordinates
        fun = ScipyValueAndGradient(formulation.objective, coordinates)
        result = scipy_minimize(
            fun,
            coordinates.to_numpy(start.x),
            method="SLSQP",
            jac=fun.has_gradient(),
            bounds=scipy_bounds(formulation, coordinates),
            constraints=_convert_constraints_for_slsqp(formulation.constraints),
            options=self._options,
            callback=(
                None
                if callback is None
                else ScipyIterateCallback(callback, coordinates)
            ),
        )
        return OptimizerResult(
            coordinates.from_numpy(result.x),
            float(result.fun),
            bool(result.success),
            str(result.message),
            int(result.nit),
        )
