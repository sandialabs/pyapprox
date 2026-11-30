"""ROL's solver over a formulation's points."""

import functools
from typing import (
    Dict,
    Generic,
    List,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    Union,
    runtime_checkable,
)

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.protocols import (
    LinearConstraintProtocol,
)
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
    StopTestProtocol,
    stopped_message,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.rol.rol_constraint import BackendRolConstraint
from pyapprox.optimization.minimize.rol.rol_linear import (
    BackendRolLinearOperator,
    ConstraintCounts,
    LinearConstraintTreatmentProtocol,
    MultiplierReader,
    ProjectedLinearConstraints,
)
from pyapprox.optimization.minimize.rol.rol_objective import BackendRolObjective
from pyapprox.optimization.minimize.rol.rol_vector import (
    RolStdVector,
    RolVector,
    RolVectors,
)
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

RolConstraint = Union[
    NonlinearConstraintProtocol[Array], LinearConstraintProtocol[Array]
]
"""A constraint the ROL solver accepts: today's backend-array constraints,
linear or nonlinear."""

# The "Step" / "Type" names ROL honors for each kind of problem, found by
# running each name and reading the algorithm ROL reports. ROL runs its
# default algorithm, silently, for any other name. Stabilized LCL is
# honored but left out: it evaluates constraints at iterates it never
# announces through update (167,526 adjoint products in one run), which
# breaks the constraint's points, and its multipliers are wrong (0.75 for a
# KKT multiplier of 3).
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
    "equality": ("Augmented Lagrangian", "Fletcher", "Composite Step"),
    "general": ("Augmented Lagrangian", "Moreau-Yosida", "Interior Point"),
}

# ROL's algorithm for a constrained problem when the parameters name none.
_DEFAULT_CONSTRAINED_STEP = "Augmented Lagrangian"

# The steps whose multipliers matched the KKT multipliers in every probe
# run (equalities and inequalities, nonlinear and lumped linear). Moreau-
# Yosida and Interior Point matched on equalities but never converged on
# an inequality; Fletcher never converged.
_MULTIPLIER_STEPS = ("Augmented Lagrangian", "Composite Step")

_INEXACT_FLAGS = ("Inexact Gradient", "Inexact Objective Function")

_AUGMENTED_LAGRANGIAN = ("Step", "Augmented Lagrangian")


@runtime_checkable
class _PartitionedVectorProtocol(Protocol):
    """ROL's vector of blocks, as its state holds an iterate with slacks.
    (Matched by structure: the vectors ROL builds are instances of pyrol's
    unwrapped class, not of ``ROL.PartitionedVector_double_t``.)"""

    def numVectors(self) -> int: ...

    def get(self, i: int) -> RolVector: ...


class _RunStateProtocol(Protocol):
    """What the observer and the result read of ROL's run state."""

    iter: int
    value: float
    iterateVec: pyrol.Vector
    statusFlag: ROL.EExitStatus


class RolIterationObserver(ROL.StatusTest_double_t, Generic[Array]):
    """A ROL status test that passes each completed iteration's state to a
    callback and ends the run when a stop test says so.

    Combined with ROL's default test, ``check`` is called once per outer
    iteration, with the state before that iteration's step; the state
    after the last step is reported by :meth:`report` once the run ends.
    With inequalities ROL's iterate holds the design iterate followed by
    slacks, and the design iterate is reported. When ROL's state holds no
    design iterate (a reduced space), reports carry none. Reported iterates
    are new columns read through ``vectors``.
    """

    def __init__(
        self,
        callback: Optional[IterationCallbackProtocol[Array]],
        iterates_in_design_space: bool,
        vectors: RolVectors[Array],
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> None:
        super().__init__(pyrol.ParameterList())
        self._callback = callback
        self._iterates = iterates_in_design_space
        self._vectors = vectors
        self._stop = stop
        self._stopped_at: Optional[int] = None

    def stopped_at(self) -> Optional[int]:
        """The iteration after which the stop test ended the run, or None."""
        return self._stopped_at

    def _design_iterate(self, vector: RolVector) -> Optional[Array]:
        if not self._iterates:
            return None
        if isinstance(vector, _PartitionedVectorProtocol):
            vector = vector.get(0)
        return self._vectors.column(vector)

    def _info(self, state: _RunStateProtocol) -> IterationInfo[Array]:
        x = self._design_iterate(state.iterateVec)
        return IterationInfo(x, state.iter, float(state.value))

    def report(self, state: _RunStateProtocol) -> None:
        """Pass ``state`` to the callback, unless it is the start
        (iteration 0)."""
        if state.iter == 0 or self._callback is None:
            return
        self._callback(self._info(state))

    def check(self, state: _RunStateProtocol) -> bool:
        """Report ``state``; False (ROL's stop) when the stop test asks."""
        self.report(state)
        if state.iter == 0 or self._stop is None:
            return True
        if self._stop(self._info(state)):
            self._stopped_at = state.iter
            return False
        return True


def rol_solve(
    solver: pyrol.Solver,
    callback: Optional[IterationCallbackProtocol[Array]],
    stop: Optional[StopTestProtocol[Array]],
    iterates_in_design_space: bool,
    vectors: RolVectors[Array],
) -> Tuple[_RunStateProtocol, Optional[int]]:
    """Run ``solver`` with the callback and stop test; return ROL's final
    state and the iteration the stop test ended the run after, or None.

    The observer is combined with ROL's default status test, which still
    ends the run on its own criteria. The final state is reported to the
    callback unless the stop test ended the run (it has been reported).
    Reported iterates are read through ``vectors``.
    """
    if callback is None and stop is None:
        solver.solve()
        state: _RunStateProtocol = solver.getAlgorithmState()
        return state, None
    observer = RolIterationObserver(callback, iterates_in_design_space, vectors, stop)
    solver.solve(observer, True)
    state = solver.getAlgorithmState()
    stopped_at = observer.stopped_at()
    if stopped_at is None:
        observer.report(state)
    return state, stopped_at


def rol_outcome(
    state: _RunStateProtocol, stopped_at: Optional[int]
) -> Tuple[bool, str]:
    """``(success, message)`` of a ROL run: converged per ROL's exit status
    with ROL's message, unless the stop test ended it."""
    if stopped_at is not None:
        return False, stopped_message(stopped_at)
    status = state.statusFlag
    return (
        bool(status == ROL.EExitStatus.EXITSTATUS_CONVERGED),
        str(ROL.EExitStatusToString(status)),
    )


def rol_setting(
    params: pyrol.ParameterList, path: Tuple[str, ...], name: str
) -> object:
    """The entry ``name`` of the sublist at ``path``, or None when absent."""
    entries = params
    for sublist in path:
        if not entries.isSublist(sublist):
            return None
        entries = entries.sublist(sublist)
    if not entries.isParameter(name):
        return None
    value: object = entries.get(name)
    return value


def rol_bound_columns(
    bkd: Backend[Array], bounds: Optional[Array]
) -> Optional[Tuple[Array, Array]]:
    """A formulation's lower and upper bound columns, or None when there
    are none or every bound is infinite.

    Raises
    ------
    ValueError
        If a lower bound exceeds its upper bound.
    """
    if bounds is None:
        return None
    lower, upper = bounds[:, 0:1], bounds[:, 1:2]
    if bkd.to_bool(bkd.any(lower > upper)):
        raise ValueError("a lower bound exceeds its upper bound")
    if bkd.to_bool(bkd.all(bkd.isinf(bounds))):
        return None
    return lower, upper


def _scaling_off(params: pyrol.ParameterList) -> bool:
    """Whether the augmented Lagrangian's problem scaling is off, so its
    multipliers are the problem's (ROL scales by default)."""
    return (
        rol_setting(params, _AUGMENTED_LAGRANGIAN, "Use Default Problem Scaling")
        is False
        and rol_setting(params, _AUGMENTED_LAGRANGIAN, "Objective Scaling")
        in (None, 1.0)
        and rol_setting(params, _AUGMENTED_LAGRANGIAN, "Constraint Scaling")
        in (None, 1.0)
    )


class BackendRolSolver(Generic[Array]):
    """ROL's solver, for objectives with bounds and linear or nonlinear
    constraints.

    The algorithm is ROL's choice for the problem unless the parameters
    name one (``"Step"`` / ``"Type"``); a name ROL would ignore for the
    problem is refused. Evaluation is exact: ROL's inexact modes are
    refused, as ROL passes a tolerance even when they are off (up to
    1.8e307 in a trust region) and the objective ignores it.

    An equality constraint (lower and upper bounds equal in every row) is
    given to ROL as ``c(x) - ub = 0``, any other as ``lb <= c(x) <= ub``.
    The result carries one multiplier block per constraint, shape
    ``(nrows, 1)``, in the formulation's order, with SciPy's sign
    (``grad f + sum_i J_i^T v_i = 0``), when ROL's algorithm is one whose
    multipliers are the problem's (augmented Lagrangian with problem
    scaling off, as :meth:`default_parameters` sets it, or composite step)
    and every constraint has one (see ``linear``); otherwise None. A start's
    multipliers seed ROL's.

    ROL works on its own C++ vectors, in doubles on the host: the start,
    bounds and multipliers cross into them once, and the objective,
    constraints, callback, stop test and result get new backend columns of
    the backend's configured dtype on its device (see
    :class:`~pyapprox.optimization.minimize.rol.rol_vector.RolVectors`).
    The solve is not differentiable through; an objective's own autodiff
    still works.

    Parameters
    ----------
    bkd : Backend
        The backend of the design columns.
    parameters : pyrol.ParameterList, optional
        ROL's parameters; :meth:`default_parameters` when None.
    linear : LinearConstraintTreatmentProtocol, optional
        How linear constraints reach ROL: projected exactly (the default)
        or lumped with the nonlinear ones.

    Raises
    ------
    ValueError
        If ``parameters`` turns on an inexact mode.
    TypeError
        If ``linear`` does not satisfy ``LinearConstraintTreatmentProtocol``.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        *,
        parameters: Optional[pyrol.ParameterList] = None,
        linear: Optional[LinearConstraintTreatmentProtocol[Array]] = None,
    ) -> None:
        params = self.default_parameters() if parameters is None else parameters
        for flag in _INEXACT_FLAGS:
            if rol_setting(params, ("General",), flag):
                raise ValueError(
                    f'parameters turn on "General" / "{flag}": this solver '
                    "evaluates exactly"
                )
        treatment: LinearConstraintTreatmentProtocol[Array] = (
            ProjectedLinearConstraints() if linear is None else linear
        )
        if not isinstance(treatment, LinearConstraintTreatmentProtocol):
            raise TypeError(
                "linear must satisfy LinearConstraintTreatmentProtocol, got "
                f"{type(treatment).__name__}"
            )
        self._bkd, self._parameters, self._linear = bkd, params, treatment
        self._vectors = RolVectors(bkd)

    @staticmethod
    def default_parameters() -> pyrol.ParameterList:
        """ROL's defaults, printing nothing, with the augmented
        Lagrangian's problem scaling off so its multipliers are the
        problem's."""
        params = pyrol.ParameterList()
        params["General"] = pyrol.ParameterList()
        params["General"]["Output Level"] = 0
        params["Step"] = pyrol.ParameterList()
        params["Step"]["Augmented Lagrangian"] = pyrol.ParameterList()
        scaling = params["Step"]["Augmented Lagrangian"]
        scaling["Use Default Problem Scaling"] = False
        scaling["Objective Scaling"] = 1.0
        scaling["Constraint Scaling"] = 1.0
        return params

    def _is_equality(self, constraint: RolConstraint[Array]) -> bool:
        bkd = self._bkd
        return bkd.to_bool(bkd.all(constraint.lb() == constraint.ub()))

    def _counts(
        self, bounded: bool, constraints: Tuple[RolConstraint[Array], ...]
    ) -> ConstraintCounts:
        counts = {
            (linear, equality): 0
            for linear in (True, False)
            for equality in (True, False)
        }
        for constraint in constraints:
            linear = isinstance(constraint, LinearConstraintProtocol)
            counts[(linear, self._is_equality(constraint))] += 1
        return ConstraintCounts(
            bounded,
            counts[(True, True)],
            counts[(True, False)],
            counts[(False, True)],
            counts[(False, False)],
        )

    def _multiplier(
        self, nrows: int, block: Optional[Array], name: str
    ) -> RolStdVector:
        if block is None:
            return self._vectors.vector(self._bkd.zeros((nrows, 1)))
        if tuple(block.shape) != (nrows, 1):
            raise ValueError(
                f"the start's multipliers for {name} must have shape "
                f"({nrows}, 1), got {tuple(block.shape)}"
            )
        return self._vectors.vector(block)

    def _add_constraint(
        self,
        problem: pyrol.Problem,
        index: int,
        constraint: RolConstraint[Array],
        block: Optional[Array],
    ) -> MultiplierReader[Array]:
        bkd, vectors = self._bkd, self._vectors
        name = f"constraint {index}"
        lower, upper = constraint.lb()[:, None], constraint.ub()[:, None]
        equality = self._is_equality(constraint)
        bounds = (
            None
            if equality
            else pyrol.Bounds(vectors.vector(lower), vectors.vector(upper))
        )
        multiplier = self._multiplier(upper.shape[0], block, name)
        read_multiplier = functools.partial(vectors.column, multiplier)
        if isinstance(constraint, LinearConstraintProtocol):
            # ROL's linear constraint is A x + b, zero for an equality.
            offset = -upper if equality else bkd.zeros_like(upper)
            linear = pyrol.LinearConstraint(
                BackendRolLinearOperator(constraint.A(), bkd), vectors.vector(offset)
            )
            return self._linear.add_linear(
                problem,
                name,
                linear,
                multiplier,
                read_multiplier,
                bounds,
                block is not None,
            )
        shift = upper if equality else bkd.zeros_like(upper)
        rol_constraint = BackendRolConstraint(constraint, shift)
        if bounds is None:
            problem.addConstraint(name, rol_constraint, multiplier)
        else:
            problem.addConstraint(name, rol_constraint, multiplier, bounds)
        return read_multiplier

    def minimize(
        self,
        formulation: Formulation[Array, Array, RolConstraint[Array]],
        start: Iterate[Array, Array],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> OptimizerResult[Array, Array]:
        """Minimize from ``start``.

        The callback gets ROL's iterate, iteration count and value after
        each iteration, and ``stop``, given the same, can end the run after
        any iteration. The result reports success when ROL's exit status
        is converged, with ROL's message and iteration count.

        Raises
        ------
        ValueError
            If the bounds are inverted, ``start`` does not fit the
            formulation, the parameters name a step type ROL does not run on
            this problem, the linear-constraint treatment refuses the
            combination of constraints, or ``start`` carries multipliers
            while the augmented Lagrangian's problem scaling is on (ROL's
            multipliers are then of the scaled problem).
        TypeError
            If a constraint is neither linear nor nonlinear.
        """
        formulation.check_start(start)
        bkd, params = self._bkd, self._parameters
        bounds = rol_bound_columns(bkd, formulation.bounds)
        constraints = formulation.constraints
        # Refused before anything reads a constraint's bounds.
        for constraint in constraints:
            if not isinstance(
                constraint, (LinearConstraintProtocol, NonlinearConstraintProtocol)
            ):
                raise TypeError(
                    "constraints must be linear or nonlinear constraints, got "
                    f"{type(constraint).__name__}"
                )
        shape = self._linear.shape(self._counts(bounds is not None, constraints))
        kind = shape.kind
        step = rol_setting(params, ("Step",), "Type")
        if step is not None and step not in _STEP_TYPES[kind]:
            raise ValueError(
                f'"Step" / "Type" {step!r} is not one ROL runs on a problem of '
                f"kind {kind!r} (or it is left out; see the module): "
                f"{', '.join(_STEP_TYPES[kind])}"
            )
        constrained = kind in ("equality", "general")
        used_step = _DEFAULT_CONSTRAINED_STEP if step is None else step
        scaled = used_step == "Augmented Lagrangian" and not _scaling_off(params)
        if constrained and scaled and start.multipliers is not None:
            raise ValueError(
                "the start carries multipliers, but the parameters turn the "
                "augmented Lagrangian's problem scaling on, so ROL's "
                "multipliers are of the scaled problem"
            )
        reports = (
            bool(constraints)
            and constrained
            and used_step in _MULTIPLIER_STEPS
            and not scaled
        )
        vectors = self._vectors
        x = vectors.vector(start.x)
        problem = pyrol.Problem(
            BackendRolObjective(formulation.objective, bkd), x, x.dual()
        )
        if bounds is not None:
            problem.addBoundConstraint(
                pyrol.Bounds(vectors.vector(bounds[0]), vectors.vector(bounds[1]))
            )
        blocks = start.multipliers
        readers = [
            self._add_constraint(
                problem, index, constraint, None if blocks is None else blocks[index]
            )
            for index, constraint in enumerate(constraints)
        ]
        self._linear.finalize(problem)
        solver = pyrol.Solver(problem, params)
        state, stopped_at = rol_solve(
            solver, callback, stop, shape.iterates_in_design_space, vectors
        )
        multipliers: Optional[Tuple[Array, ...]] = None
        if reports:
            read = [reader() for reader in readers]
            present: List[Array] = [block for block in read if block is not None]
            if len(present) == len(read):
                multipliers = tuple(present)
        return OptimizerResult(
            vectors.column(x),
            float(state.value),
            *rol_outcome(state, stopped_at),
            int(state.iter),
            multipliers,
        )
