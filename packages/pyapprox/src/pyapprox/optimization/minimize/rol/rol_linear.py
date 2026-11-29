"""Linear constraints for ROL: the operator, and how the solver hands
linear constraints to ROL (projected exactly, or lumped with the
nonlinear ones)."""

import warnings
from dataclasses import dataclass
from typing import Callable, Generic, Optional, Protocol, runtime_checkable

from pyapprox.optimization.minimize.rol.rol_update import BackendVectorReader
from pyapprox.optimization.minimize.rol.rol_vector import BackendRolVector
from pyapprox.util.backends.protocols import Array
from pyapprox.util.optional_deps import missing_dependency_message

try:
    import pyrol
except ImportError as err:
    raise ImportError(
        missing_dependency_message("rol-python", __name__, "rol")
    ) from err

MultiplierReader = Callable[[], Optional[Array]]
"""Reads a constraint's multiplier block after the run, or None when ROL
computes none for it."""


class BackendRolLinearOperator(pyrol.LinearOperator, BackendVectorReader[Array]):
    """ROL's linear operator ``v -> A v`` for a backend matrix ``A``.

    Parameters
    ----------
    A : Array
        The matrix. Shape: ``(nrows, nvars)``.
    """

    def __init__(self, A: Array) -> None:
        super().__init__()
        self._A = A

    def apply(self, hv: pyrol.Vector, v: pyrol.Vector, tol: float) -> None:
        column: Array = self._vector(v).column()
        self._vector(hv).set_column(self._A @ column)

    def applyAdjoint(self, hv: pyrol.Vector, v: pyrol.Vector, tol: float) -> None:
        column: Array = self._vector(v).column()
        self._vector(hv).set_column(self._A.T @ column)


@dataclass(frozen=True)
class ConstraintCounts:
    """How many constraints of each sort a problem has.

    Attributes
    ----------
    bounded : bool
        Whether some bound on the design variables is finite.
    linear_equalities, linear_inequalities : int
        Linear constraints whose lower and upper bounds agree in every row,
        and the others.
    nonlinear_equalities, nonlinear_inequalities : int
        The same for nonlinear constraints.
    """

    bounded: bool
    linear_equalities: int
    linear_inequalities: int
    nonlinear_equalities: int
    nonlinear_inequalities: int


@dataclass(frozen=True)
class RolProblemShape:
    """What ROL makes of a problem's constraints.

    Attributes
    ----------
    kind : str
        ``"unconstrained"``, ``"bounds"``, ``"equality"`` or ``"general"``:
        which algorithms ROL runs on it.
    iterates_in_design_space : bool
        Whether ROL's run state holds the design iterate (or the design
        iterate with slacks). False when ROL optimizes over a reduced space
        and maps back to the design space only at the end.
    """

    kind: str
    iterates_in_design_space: bool


def _kind_without_constraints(counts: ConstraintCounts) -> str:
    return "bounds" if counts.bounded else "unconstrained"


@runtime_checkable
class LinearConstraintTreatmentProtocol(Protocol[Array]):
    """How the ROL solver hands linear constraints to ROL."""

    def shape(self, counts: ConstraintCounts) -> RolProblemShape:
        """What ROL makes of a problem with these constraints.

        Raises
        ------
        ValueError
            If ROL cannot run the combination.
        """
        ...

    def add_linear(
        self,
        problem: pyrol.Problem,
        name: str,
        constraint: pyrol.LinearConstraint,
        multiplier: BackendRolVector[Array],
        bounds: Optional[pyrol.Bounds],
        start_given: bool,
    ) -> MultiplierReader[Array]:
        """Add one linear constraint, equality when ``bounds`` is None;
        ``multiplier`` holds the start's block when ``start_given``."""
        ...

    def finalize(self, problem: pyrol.Problem) -> None:
        """Finalize ``problem`` once every constraint is added."""
        ...


class ProjectedLinearConstraints(Generic[Array]):
    """Linear constraints held exactly by ROL's polyhedral projection.

    Every iterate satisfies them. ROL computes no multipliers for them, so
    a run with linear constraints reports none and ignores, with a warning,
    a start's blocks for them. Linear constraints alone leave the problem
    unconstrained (equalities) or bound-constrained (otherwise, or with
    bounds); with nonlinear ones, the nonlinear constraints and bounds
    decide. With linear equalities and neither bounds nor linear
    inequalities, ROL optimizes over ``x - x_f`` (``x_f`` a feasible point)
    and maps back only at the end, so its run state holds no design
    iterate. ROL crashes (a segmentation fault) on a projected linear
    inequality with a nonlinear equality, so that combination is refused.
    """

    def shape(self, counts: ConstraintCounts) -> RolProblemShape:
        reduced = (
            counts.linear_equalities > 0
            and counts.linear_inequalities == 0
            and not counts.bounded
        )
        return RolProblemShape(self._kind(counts), not reduced)

    @staticmethod
    def _kind(counts: ConstraintCounts) -> str:
        nonlinear = counts.nonlinear_equalities + counts.nonlinear_inequalities
        if nonlinear == 0:
            if counts.linear_inequalities > 0:
                return "bounds"
            return _kind_without_constraints(counts)
        if counts.linear_inequalities > 0 and counts.nonlinear_equalities > 0:
            raise ValueError(
                "ROL crashes on a projected linear inequality with a nonlinear "
                "equality: use LumpedLinearConstraints for this problem"
            )
        if counts.nonlinear_inequalities == 0 and not counts.bounded:
            return "equality"
        return "general"

    def add_linear(
        self,
        problem: pyrol.Problem,
        name: str,
        constraint: pyrol.LinearConstraint,
        multiplier: BackendRolVector[Array],
        bounds: Optional[pyrol.Bounds],
        start_given: bool,
    ) -> MultiplierReader[Array]:
        if start_given:
            warnings.warn(
                f"linear constraint {name} is projected, so its starting "
                "multipliers are ignored",
                UserWarning,
                stacklevel=4,
            )
        if bounds is None:
            problem.addLinearConstraint(name, constraint, multiplier)
        else:
            problem.addLinearConstraint(name, constraint, multiplier, bounds)
        return _no_multiplier

    def finalize(self, problem: pyrol.Problem) -> None:
        problem.finalize(False, False, pyrol.getCout())


class LumpedLinearConstraints(Generic[Array]):
    """Linear constraints handled with the nonlinear ones, by ROL's
    penalty, barrier or composite-step algorithms.

    Iterates satisfy them only as the run converges, and their multipliers
    are reported like those of nonlinear constraints. Any constraint makes
    the problem an equality-constrained one (only equalities, no bounds)
    or a general one.
    """

    def shape(self, counts: ConstraintCounts) -> RolProblemShape:
        equalities = counts.linear_equalities + counts.nonlinear_equalities
        inequalities = counts.linear_inequalities + counts.nonlinear_inequalities
        if equalities + inequalities == 0:
            kind = _kind_without_constraints(counts)
        elif inequalities == 0 and not counts.bounded:
            kind = "equality"
        else:
            kind = "general"
        return RolProblemShape(kind, True)

    def add_linear(
        self,
        problem: pyrol.Problem,
        name: str,
        constraint: pyrol.LinearConstraint,
        multiplier: BackendRolVector[Array],
        bounds: Optional[pyrol.Bounds],
        start_given: bool,
    ) -> MultiplierReader[Array]:
        if bounds is None:
            problem.addLinearConstraint(name, constraint, multiplier)
        else:
            problem.addLinearConstraint(name, constraint, multiplier, bounds)
        return multiplier.column

    def finalize(self, problem: pyrol.Problem) -> None:
        problem.finalize(True, False, pyrol.getCout())


def _no_multiplier() -> None:
    return None
