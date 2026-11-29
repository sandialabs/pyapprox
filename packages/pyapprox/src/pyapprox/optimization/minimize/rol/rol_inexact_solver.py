"""ROL's inexact trust region over a formulation's inexact points."""

from typing import Dict, Generic, Optional, Tuple, TypeVar

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import IterationCallbackProtocol
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.rol.rol_inexact import (
    BackendRolInexactObjective,
    InexactPointObjectiveProtocol,
)
from pyapprox.optimization.minimize.rol.rol_solver import (
    BackendRolSolver,
    RolIterationObserver,
    rol_bound_columns,
    rol_setting,
)
from pyapprox.optimization.minimize.rol.rol_vector import BackendRolVector
from pyapprox.util.backends.protocols import Array, Backend
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
    from pyrol.pyrol import ROL
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err

M = TypeVar("M")

_TRUST_REGION = ("Step", "Trust Region")
_GRADIENT_TOLERANCE = ("Step", "Trust Region", "Inexact", "Gradient")
_INEXACT_FLAGS = ("Inexact Gradient", "Inexact Objective Function")

# ROL's bound-constrained trust-region models, and whether each reads the
# inexact flags: Kelley-Sachs and Coleman-Li evaluate exactly whatever the
# flags say (read from ROL's TypeB algorithm sources).
_INEXACT_BOUND_MODELS: Dict[str, bool] = {
    "Lin-More": True,
    "SPG": True,
    "Kelley-Sachs": False,
    "Coleman-Li": False,
}


def _sublist(params: pyrol.ParameterList, name: str) -> pyrol.ParameterList:
    """The sublist ``name`` of ``params``, added when absent (Teuchos'
    ``sublist`` raises ``KeyError`` on a missing name)."""
    if not params.isSublist(name):
        params[name] = pyrol.ParameterList()
    sub: pyrol.ParameterList = params[name]
    return sub


class BackendRolInexactTrustRegion(Generic[Array]):
    """ROL's trust region in inexact mode, for objectives with at most box
    bounds whose points are evaluated to the tolerance ROL asks.

    ROL asks for each value and gradient to a tolerance tied to the trust
    region radius and the predicted reduction, tightening it as the run
    converges; the objective's inexact points (see
    :class:`~pyapprox.optimization.minimize.rol.rol_inexact.InexactPointObjectiveProtocol`)
    receive it. The tolerance only goes in: ROL is not told the accuracy a
    point achieved. Unconstrained problems run ROL's unconstrained trust
    region; bounded ones its bound-constrained one with the Lin-More model
    (ROL's default) or TR-SPG.

    The parameters are copied, then given the inexact flags, ``"Step"`` /
    ``"Type"`` ``"Trust Region"``, the gradient tolerance scaling, and an
    initial radius when they set none: ROL otherwise asks for the first
    gradient to a tolerance taken from a radius it has not yet set (``-1``
    with bounds, ``1e2 |x0|``, zero at the origin, without).

    The result reports success when ROL's exit status is converged; its
    value is ROL's, an inexact value at the last iterate.

    Parameters
    ----------
    bkd : Backend
        The backend of the design columns; ROL's vectors hold them.
    parameters : pyrol.ParameterList, optional
        ROL's parameters; :meth:`BackendRolSolver.default_parameters` when
        None. They are copied, never changed.
    tolerance_scaling : float
        ROL's ``"Inexact"`` / ``"Gradient"`` ``"Tolerance Scaling"``: the
        gradient tolerance as a fraction of the radius.
    initial_radius : float
        The initial radius when the parameters set none.

    Raises
    ------
    ValueError
        If ``tolerance_scaling`` or ``initial_radius`` is not positive, or
        the parameters turn an inexact flag off, name a step type other
        than the trust region, set the gradient tolerance scaling, set a
        non-positive initial radius, or name a bound-constrained model that
        evaluates exactly.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        *,
        parameters: Optional[pyrol.ParameterList] = None,
        tolerance_scaling: float = 0.1,
        initial_radius: float = 1.0,
    ) -> None:
        for name, value in (
            ("tolerance_scaling", tolerance_scaling),
            ("initial_radius", initial_radius),
        ):
            if not value > 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
        params = (
            BackendRolSolver.default_parameters()
            if parameters is None
            else pyrol.ParameterList(parameters)
        )
        self._refuse(params)
        general = _sublist(params, "General")
        for flag in _INEXACT_FLAGS:
            general[flag] = True
        step = _sublist(params, "Step")
        step["Type"] = "Trust Region"
        trust_region = _sublist(step, "Trust Region")
        if not trust_region.isParameter("Initial Radius"):
            trust_region["Initial Radius"] = float(initial_radius)
        gradient = _sublist(_sublist(trust_region, "Inexact"), "Gradient")
        gradient["Tolerance Scaling"] = float(tolerance_scaling)
        self._bkd, self._parameters = bkd, params

    @staticmethod
    def _refuse(params: pyrol.ParameterList) -> None:
        for flag in _INEXACT_FLAGS:
            if rol_setting(params, ("General",), flag) is False:
                raise ValueError(
                    f'parameters turn "General" / "{flag}" off: this solver '
                    "evaluates inexactly"
                )
        step = rol_setting(params, ("Step",), "Type")
        if step is not None and step != "Trust Region":
            raise ValueError(
                f'"Step" / "Type" {step!r}: the inexact solver runs ROL\'s '
                "trust region only"
            )
        if rol_setting(params, _GRADIENT_TOLERANCE, "Tolerance Scaling") is not None:
            raise ValueError(
                "parameters set the gradient tolerance scaling; pass "
                "tolerance_scaling instead"
            )
        radius = rol_setting(params, _TRUST_REGION, "Initial Radius")
        if isinstance(radius, float) and not radius > 0.0:
            raise ValueError(
                f"the initial radius must be positive, got {radius}: ROL "
                "derives the first gradient tolerance from it"
            )
        model = rol_setting(params, _TRUST_REGION, "Subproblem Model")
        if model is not None and not _INEXACT_BOUND_MODELS.get(str(model), False):
            raise ValueError(
                f'"Subproblem Model" {model!r} evaluates exactly or is not one '
                "of ROL's; use "
                + " or ".join(name for name, ok in _INEXACT_BOUND_MODELS.items() if ok)
            )

    def parameters(self) -> pyrol.ParameterList:
        """A copy of the parameters ROL runs with."""
        return pyrol.ParameterList(self._parameters)

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array, M],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
    ) -> OptimizerResult[Array]:
        """Minimize from ``start``.

        Raises
        ------
        TypeError
            If the formulation's objective does not satisfy
            ``InexactPointObjectiveProtocol``.
        ValueError
            If ``formulation`` has constraints, its bounds are inverted, or
            ``start`` does not fit it.
        """
        # The signature takes only unconstrained formulations, so mypy
        # refuses constraints; this refuses them from untyped callers.
        if formulation.constraints:
            raise ValueError(
                "the inexact trust region handles box bounds only; the "
                f"formulation has {len(formulation.constraints)} constraints"
            )
        objective = formulation.objective
        if not isinstance(objective, InexactPointObjectiveProtocol):
            raise TypeError(
                "the objective must satisfy InexactPointObjectiveProtocol "
                "(points evaluated to ROL's tolerance, e.g. "
                f"BackendInexactObjective), got {type(objective).__name__}"
            )
        formulation.check_start(start)
        bkd = self._bkd
        bounds: Optional[Tuple[Array, Array]] = rol_bound_columns(
            bkd, formulation.bounds
        )
        x = BackendRolVector(bkd.copy(start.x), bkd)
        problem = pyrol.Problem(BackendRolInexactObjective(objective, bkd), x, x.dual())
        if bounds is not None:
            problem.addBoundConstraint(
                pyrol.Bounds(
                    BackendRolVector(bounds[0], bkd), BackendRolVector(bounds[1], bkd)
                )
            )
        solver = pyrol.Solver(problem, self._parameters)
        if callback is None:
            solver.solve()
        else:
            observer = RolIterationObserver(callback, True)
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
