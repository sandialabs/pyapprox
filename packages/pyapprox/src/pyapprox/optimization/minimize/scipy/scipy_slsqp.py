"""SciPy's SLSQP over a formulation's points."""

import warnings
from typing import Any, Dict, Generic, Optional, TypeVar, Union

from scipy.optimize import minimize as scipy_minimize

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.protocols import (
    LinearConstraintProtocol,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.point_adapters import (
    IterateCallback,
    ValueAndGradient,
    scipy_bounds,
)
from pyapprox.optimization.minimize.scipy.run_protocols import (
    IterationCallbackProtocol,
    NumpyCoordinatesProtocol,
)
from pyapprox.optimization.minimize.scipy.slsqp import (
    _convert_constraints_for_slsqp,
)
from pyapprox.util.backends.protocols import Array

V = TypeVar("V")
A = TypeVar("A")
M = TypeVar("M")


class ScipySLSQP(Generic[V, A]):
    """SLSQP, for objectives with bounds and linear or nonlinear
    constraints.

    Each constraint is evaluated once per iterate (see
    ``_convert_constraints_for_slsqp``). Constraint values and jacobians
    are separate SciPy callables with no shared-iterate contract, so a
    constraint whose value and jacobian share a solve pays it twice.
    SLSQP cannot start from given multipliers and reports none.

    Parameters
    ----------
    coordinates : NumpyCoordinatesProtocol
        The NumPy map of the design space.
    maxiter, ftol : optional
        SciPy's options of the same names; SciPy's defaults when None.
    """

    def __init__(
        self,
        coordinates: NumpyCoordinatesProtocol[V, A],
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
        formulation: Formulation[
            V,
            A,
            Union[NonlinearConstraintProtocol[Array], LinearConstraintProtocol[Array]],
        ],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
    ) -> OptimizerResult[V, M]:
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
        fun = ValueAndGradient(formulation.objective, coordinates)
        result = scipy_minimize(
            fun,
            coordinates.to_numpy(start.x),
            method="SLSQP",
            jac=fun.has_gradient(),
            bounds=scipy_bounds(formulation, coordinates),
            constraints=_convert_constraints_for_slsqp(formulation.constraints),
            options=self._options,
            callback=(
                None if callback is None else IterateCallback(callback, coordinates)
            ),
        )
        return OptimizerResult(
            coordinates.from_numpy(result.x),
            float(result.fun),
            bool(result.success),
            str(result.message),
            int(result.nit),
        )
