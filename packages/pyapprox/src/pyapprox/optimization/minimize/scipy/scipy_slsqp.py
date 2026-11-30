"""SciPy's SLSQP over a formulation's points."""

import warnings
from functools import partial
from typing import Any, Dict, Generic, List, Optional, Tuple, TypeVar

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from pyapprox.functions.numpy.adapter import (
    NumpyArray,
    NumpyDerivativesAdapter,
    NumpyFn,
)
from pyapprox.functions.protocols.constraint import (
    NonlinearConstraintProtocol,
)
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.linear import (
    PyApproxLinearConstraint,
)
from pyapprox.optimization.minimize.constraints.protocols import (
    SequenceOfConstraintProtocols,
)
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
from pyapprox.util.backends.protocols import Array

M = TypeVar("M")


def _linear_fun_minus_bound(
    matrix: NumpyArray, bound: NumpyArray, x: NumpyArray
) -> NumpyArray:
    return np.asarray(matrix @ x - bound)


def _linear_jac(matrix: NumpyArray, x: NumpyArray) -> NumpyArray:
    return matrix


def _nonlinear_fun_minus_bound(
    adapter: NumpyDerivativesAdapter[Array],
    bound: NumpyArray,
    x: NumpyArray,
) -> NumpyArray:
    return np.asarray(adapter(x[:, None])[:, 0] - bound)


def _nonlinear_jac(np_jac: NumpyFn, x: NumpyArray) -> NumpyArray:
    return np_jac(x[:, None])


def _nonlinear_stacked(
    adapter: NumpyDerivativesAdapter[Array],
    lower: NumpyArray,
    upper: NumpyArray,
    lb: NumpyArray,
    ub: NumpyArray,
    x: NumpyArray,
) -> NumpyArray:
    """``f(x)[lower] - lb`` then ``ub - f(x)[upper]``, from one evaluation."""
    values = adapter(x[:, None])[:, 0]
    return np.concatenate((values[lower] - lb, ub - values[upper]))


def _nonlinear_stacked_jac(
    np_jac: NumpyFn, lower: NumpyArray, upper: NumpyArray, x: NumpyArray
) -> NumpyArray:
    jac = np_jac(x[:, None])
    return np.vstack((jac[lower], -jac[upper]))


def _bounded_rows(
    lb: NumpyArray, ub: NumpyArray
) -> Tuple[bool, NumpyArray, NumpyArray]:
    """Whether every row is an equality, else the rows bounded each way.

    A constraint whose rows are all equalities is held as one equality.
    Otherwise every finite bound is held row by row, whatever the other
    rows' bounds are -- an equality row in a mixed constraint by both of
    its bounds.
    """
    finite_lb, finite_ub = np.isfinite(lb), np.isfinite(ub)
    all_equal = bool(np.all(finite_lb & finite_ub) and np.allclose(lb, ub))
    return all_equal, np.flatnonzero(finite_lb), np.flatnonzero(finite_ub)


def _unbounded(constraint: object) -> ValueError:
    """A constraint none of whose rows has a finite bound constrains nothing.

    Almost always a wrong or swapped bound array, so it is refused rather
    than dropped: dropping it is how a constraint can be ignored silently.
    """
    return ValueError(
        f"{type(constraint).__name__} has no finite bound on any row, so "
        "it constrains nothing; check its lb() and ub()"
    )


def _convert_constraints_for_slsqp(
    constraints: SequenceOfConstraintProtocols[Array],
) -> List[Dict[str, Any]]:
    """Convert constraints to SLSQP dict format.

    SLSQP expects constraints as dicts with keys 'type', 'fun', and
    optionally 'jac'. Inequality constraints must satisfy fun(x) >= 0,
    equality constraints must satisfy fun(x) == 0.

    Each constraint ``lb <= f(x) <= ub`` becomes exactly one dict, so it
    is evaluated once per point -- SciPy calls every dict separately, so
    splitting one constraint into several would evaluate it once each:

    - every row an equality: ``f(x) - lb == 0``;
    - otherwise one inequality stacking ``f_i(x) - lb_i >= 0`` over the
      rows with a finite lower bound and ``ub_i - f_i(x) >= 0`` over
      those with a finite upper bound, so each finite bound is held
      whatever the other rows' bounds are.

    An equality row in a constraint that also has inequality rows is
    therefore held as two opposing inequalities, which SLSQP converges
    on more slowly than on a true equality. Passing equality rows as a
    constraint of their own holds them as equalities, at the price of a
    second evaluation if they share work with the other rows.
    """
    slsqp_constraints: List[Dict[str, Any]] = []

    for constraint in constraints:
        if isinstance(constraint, PyApproxLinearConstraint):
            bkd = constraint.bkd()
            matrix_np = bkd.to_numpy(constraint.A())
            lb_np = bkd.to_numpy(constraint.lb())
            ub_np = bkd.to_numpy(constraint.ub())
            all_equal, lower, upper = _bounded_rows(lb_np, ub_np)
            if all_equal:
                slsqp_constraints.append(
                    {
                        "type": "eq",
                        "fun": partial(_linear_fun_minus_bound, matrix_np, lb_np),
                        "jac": partial(_linear_jac, matrix_np),
                    }
                )
                continue
            if lower.size + upper.size == 0:
                raise _unbounded(constraint)
            # The stacked inequality is itself linear:
            # [A_lower; -A_upper] x - [lb_lower; -ub_upper] >= 0.
            stacked = np.vstack((matrix_np[lower], -matrix_np[upper]))
            offsets = np.concatenate((lb_np[lower], -ub_np[upper]))
            slsqp_constraints.append(
                {
                    "type": "ineq",
                    "fun": partial(_linear_fun_minus_bound, stacked, offsets),
                    "jac": partial(_linear_jac, stacked),
                }
            )
            continue

        # Nonlinear constraint: capability read from its Derivatives bundle
        if not isinstance(constraint, NonlinearConstraintProtocol):
            raise TypeError(
                "constraint must satisfy NonlinearConstraintProtocol or be "
                f"a PyApproxLinearConstraint, got {type(constraint).__name__}"
            )
        adapter = NumpyDerivativesAdapter(constraint, constraint.derivatives())
        np_jac = adapter.jacobian()
        con_bkd = constraint.bkd()
        lb_np = con_bkd.to_numpy(constraint.lb())
        ub_np = con_bkd.to_numpy(constraint.ub())
        all_equal, lower, upper = _bounded_rows(lb_np, ub_np)
        if all_equal:
            entry: Dict[str, Any] = {
                "type": "eq",
                "fun": partial(_nonlinear_fun_minus_bound, adapter, lb_np),
            }
            if np_jac is not None:
                entry["jac"] = partial(_nonlinear_jac, np_jac)
            slsqp_constraints.append(entry)
            continue
        if lower.size + upper.size == 0:
            raise _unbounded(constraint)
        entry = {
            "type": "ineq",
            "fun": partial(
                _nonlinear_stacked,
                adapter,
                lower,
                upper,
                lb_np[lower],
                ub_np[upper],
            ),
        }
        if np_jac is not None:
            entry["jac"] = partial(_nonlinear_stacked_jac, np_jac, lower, upper)
        slsqp_constraints.append(entry)

    return slsqp_constraints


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
