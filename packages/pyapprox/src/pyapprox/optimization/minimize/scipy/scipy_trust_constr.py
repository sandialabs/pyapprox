"""SciPy's trust-constr over a formulation's points."""

import warnings
from typing import Any, Dict, Generic, Optional, Tuple, TypeVar

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    StopTestProtocol,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.point_adapters import (
    ScipyHessian,
    ScipyValueAndGradient,
    scipy_bounds,
    scipy_outcome,
    scipy_run_callback,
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


class ScipyTrustConstr(Generic[Array]):
    """trust-constr, for objectives with bounds and linear or nonlinear
    constraints, using the objective's Hessian products when its points
    give them (SciPy's BFGS approximation otherwise).

    Bounds are kept feasible. The result carries one multiplier block per
    constraint, shape ``(nrows, 1)``, in the formulation's order, with
    SciPy's sign (the Lagrangian is ``f + sum_i v_i^T c_i``); bound
    multipliers are not reported. trust-constr cannot start from given
    multipliers.

    The design space is backend columns, as today's constraints are
    backend-array functions.

    Parameters
    ----------
    coordinates : NumpyCoordinatesProtocol
        The NumPy map of the design space.
    maxiter, gtol, xtol, barrier_tol, initial_tr_radius : optional
        SciPy's options of the same names; SciPy's defaults when None.
    """

    def __init__(
        self,
        coordinates: NumpyCoordinatesProtocol[Array, Array],
        *,
        maxiter: Optional[int] = None,
        gtol: Optional[float] = None,
        xtol: Optional[float] = None,
        barrier_tol: Optional[float] = None,
        initial_tr_radius: Optional[float] = None,
    ) -> None:
        if not isinstance(coordinates, NumpyCoordinatesProtocol):
            raise TypeError(
                "coordinates must satisfy NumpyCoordinatesProtocol, got "
                f"{type(coordinates).__name__}"
            )
        self._coordinates = coordinates
        options = {
            "maxiter": maxiter,
            "gtol": gtol,
            "xtol": xtol,
            "barrier_tol": barrier_tol,
            "initial_tr_radius": initial_tr_radius,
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
    ) -> OptimizerResult[Array, Array]:
        """Minimize from ``start``; starting multipliers are ignored, with
        a warning. ``stop`` can end the run after any iteration.

        Raises
        ------
        ValueError
            If the bounds are inverted or ``start`` does not fit the
            formulation.
        TypeError
            If a constraint is neither linear nor nonlinear.
        """
        formulation.check_start(start)
        if start.multipliers is not None:
            warnings.warn(
                "trust-constr cannot start from given multipliers; they are ignored",
                UserWarning,
                stacklevel=2,
            )
        coordinates = self._coordinates
        objective = formulation.objective
        fun = ScipyValueAndGradient(objective, coordinates)
        constraints = formulation.constraints
        # One at a time: convert_constraints puts linear ones first, and the
        # multipliers must follow the formulation's order.
        converted = [convert_constraints([constraint])[0] for constraint in constraints]
        run_callback = scipy_run_callback(callback, stop, coordinates)
        result = scipy_minimize(
            fun,
            coordinates.to_numpy(start.x),
            method="trust-constr",
            jac=fun.has_gradient(),
            hess=(
                ScipyHessian(objective, coordinates)
                if objective.capabilities().hvp
                else None
            ),
            bounds=scipy_bounds(formulation, coordinates, keep_feasible=True),
            constraints=converted,
            options=self._options,
            callback=run_callback,
        )
        success, message = scipy_outcome(result, run_callback)
        multipliers: Optional[Tuple[Array, ...]] = None
        if constraints:
            # SciPy lists the constraints' multipliers in the order given,
            # then the bounds'.
            multipliers = tuple(
                constraint.bkd().asarray(np.array(block, dtype=np.float64)[:, None])
                for constraint, block in zip(constraints, result.v)
            )
        return OptimizerResult(
            coordinates.from_numpy(result.x),
            float(result.fun),
            success,
            message,
            int(result.nit),
            multipliers,
        )
