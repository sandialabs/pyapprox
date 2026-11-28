"""ROL's solver over a formulation's points."""

from typing import Dict, Generic, Optional, Protocol, Tuple, TypeVar

import pyrol
from pyrol.pyrol import ROL

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.rol.rol_objective import BackendRolObjective
from pyapprox.optimization.minimize.rol.rol_vector import BackendRolVector
from pyapprox.optimization.minimize.scipy.run_protocols import (
    IterationCallbackProtocol,
    IterationInfo,
)
from pyapprox.util.backends.protocols import Array, Backend

M = TypeVar("M")

# The "Step" / "Type" names ROL honors for each kind of problem, found by
# running each name and reading the algorithm ROL reports. ROL runs its
# default algorithm, silently, for any other name.
_STEP_TYPES: Dict[str, Tuple[str, ...]] = {
    "unconstrained": ("Line Search", "Trust Region", "Bundle"),
    "bounds": (
        "Line Search",
        "Trust Region",
        "Moreau-Yosida",
        "Primal Dual Active Set",
        "Interior Point",
        "Spectral Gradient",
    ),
    "equality": (
        "Augmented Lagrangian",
        "Fletcher",
        "Composite Step",
        "Stabilized LCL",
    ),
    "general": (
        "Augmented Lagrangian",
        "Moreau-Yosida",
        "Interior Point",
        "Stabilized LCL",
    ),
}

_INEXACT_FLAGS = ("Inexact Gradient", "Inexact Objective Function")


class _RunStateProtocol(Protocol):
    """What the observer reads of ROL's run state."""

    iter: int
    value: float
    iterateVec: pyrol.Vector


class _IterationObserver(ROL.StatusTest_double_t, Generic[Array]):
    """A ROL status test that never stops the run and passes each completed
    iteration's state to a callback.

    Combined with ROL's default test, ``check`` is called once per outer
    iteration, with the state before that iteration's step; the state
    after the last step is reported by :meth:`report` once the run ends.
    """

    def __init__(self, callback: IterationCallbackProtocol[Array]) -> None:
        super().__init__(pyrol.ParameterList())
        self._callback = callback

    def report(self, state: _RunStateProtocol) -> None:
        """Pass ``state`` on, unless it is the start (iteration 0)."""
        if state.iter == 0:
            return
        vector = state.iterateVec
        if not isinstance(vector, BackendRolVector):
            raise TypeError(
                f"expected a BackendRolVector iterate, got {type(vector).__name__}"
            )
        column: Array = vector.column()
        self._callback(IterationInfo(column, state.iter, float(state.value)))

    def check(self, state: _RunStateProtocol) -> bool:
        self.report(state)
        return True


def _setting(params: pyrol.ParameterList, sublist: str, name: str) -> object:
    """``params[sublist][name]``, or None when either is absent."""
    if not params.isSublist(sublist):
        return None
    entries = params.sublist(sublist)
    if not entries.isParameter(name):
        return None
    value: object = entries.get(name)
    return value


class BackendRolSolver(Generic[Array]):
    """ROL's solver, for objectives with bounds.

    The algorithm is ROL's choice for the problem unless the parameters
    name one (``"Step"`` / ``"Type"``). Evaluation is exact: ROL's
    inexact modes are refused, as ROL passes a tolerance even when they are
    off (up to 1.8e307 in a trust region) and the objective ignores it.
    Formulations with constraints are refused.

    Parameters
    ----------
    bkd : Backend
        The backend of the design columns; ROL's vectors hold them.
    parameters : pyrol.ParameterList, optional
        ROL's parameters; :meth:`default_parameters` when None.

    Raises
    ------
    ValueError
        If ``parameters`` turns on an inexact mode.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        *,
        parameters: Optional[pyrol.ParameterList] = None,
    ) -> None:
        params = self.default_parameters() if parameters is None else parameters
        for flag in _INEXACT_FLAGS:
            if _setting(params, "General", flag):
                raise ValueError(
                    f'parameters turn on "General" / "{flag}": this solver '
                    "evaluates exactly"
                )
        self._bkd, self._parameters = bkd, params

    @staticmethod
    def default_parameters() -> pyrol.ParameterList:
        """ROL's defaults, printing nothing."""
        params = pyrol.ParameterList()
        params["General"] = pyrol.ParameterList()
        params["General"]["Output Level"] = 0
        return params

    def _bounds(
        self, formulation: Formulation[Array, Array]
    ) -> Optional[Tuple[Array, Array]]:
        bounds = formulation.bounds
        if bounds is None:
            return None
        bkd = self._bkd
        lower, upper = bounds[:, 0:1], bounds[:, 1:2]
        if bkd.to_bool(bkd.any(lower > upper)):
            raise ValueError("a lower bound exceeds its upper bound")
        if bkd.to_bool(bkd.all(bkd.isinf(bounds))):
            return None
        return lower, upper

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array, M],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
    ) -> OptimizerResult[Array]:
        """Minimize from ``start``.

        The callback gets ROL's iterate, iteration count and value after
        each iteration. The result reports success when ROL's exit status
        is converged, with ROL's message and iteration count.

        Raises
        ------
        ValueError
            If the formulation has constraints, the bounds are inverted,
            ``start`` does not fit the formulation, or the parameters name a
            step type ROL does not run on this problem.
        """
        formulation.check_start(start)
        if formulation.constraints:
            raise ValueError("BackendRolSolver does not take constraints")
        bkd, params = self._bkd, self._parameters
        bounds = self._bounds(formulation)
        kind = "unconstrained" if bounds is None else "bounds"
        step = _setting(params, "Step", "Type")
        if step is not None and step not in _STEP_TYPES[kind]:
            raise ValueError(
                f'"Step" / "Type" {step!r} is not one ROL runs on a problem '
                f"with {'no constraints' if bounds is None else 'bounds'}: "
                f"{', '.join(_STEP_TYPES[kind])}"
            )
        x = BackendRolVector(bkd.copy(start.x), bkd)
        problem = pyrol.Problem(
            BackendRolObjective(formulation.objective, bkd), x, x.dual()
        )
        if bounds is not None:
            problem.addBoundConstraint(
                pyrol.Bounds(
                    BackendRolVector(bounds[0], bkd), BackendRolVector(bounds[1], bkd)
                )
            )
        problem.finalize(False, False, pyrol.getCout())
        solver = pyrol.Solver(problem, params)
        if callback is None:
            solver.solve()
        else:
            observer = _IterationObserver(callback)
            # True combines the observer with ROL's default status test,
            # which still decides when the run stops.
            solver.solve(observer, True)
        state = solver.getAlgorithmState()
        if callback is not None:
            observer.report(state)
        status = state.statusFlag
        return OptimizerResult(
            x.column(),
            float(state.value),
            status == ROL.EExitStatus.EXITSTATUS_CONVERGED,
            ROL.EExitStatusToString(status),
            int(state.iter),
        )
