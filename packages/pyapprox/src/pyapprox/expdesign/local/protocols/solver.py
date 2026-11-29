"""
Protocols for local OED solvers and the optimizer runs they make.

Solvers find optimal design weights by minimizing a criterion subject to
simplex constraints (sum = 1, weights >= 0), with an optimizer the caller
injects (or the solver's fixed default). The optimizer holds only its
options, so one instance serves every solve.
"""

from typing import Generic, Optional, Protocol, Union, runtime_checkable

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.protocols import (
    LinearConstraintProtocol,
)
from pyapprox.util.backends.protocols import Array, Array_co, Backend

OEDConstraint = Union[
    NonlinearConstraintProtocol[Array], LinearConstraintProtocol[Array]
]
"""A constraint of a design problem: the simplex constraint, or a
risk-measure constraint of a transformed problem."""


@runtime_checkable
class OEDOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of a design solve, as the solvers read it."""

    def fun(self) -> float:
        """The criterion at the optimum."""
        ...

    def success(self) -> bool:
        """Whether the optimizer's convergence tests were met."""
        ...

    def message(self) -> str:
        """Why the run ended."""
        ...

    def optima(self) -> Array_co:
        """The optimum, shape (nvars, 1)."""
        ...


@runtime_checkable
class OEDOptimizerProtocol(Protocol, Generic[Array]):
    """The run a design solver makes: minimize the formulation's
    objective from ``start`` under its bounds and constraints."""

    def minimize(
        self,
        formulation: Formulation[Array, Array, OEDConstraint[Array]],
        start: Iterate[Array],
    ) -> OEDOptimizationResultProtocol[Array]: ...


def check_oed_optimizer(optimizer: OEDOptimizerProtocol[Array]) -> None:
    """Raise TypeError unless ``optimizer`` satisfies OEDOptimizerProtocol
    (for untyped callers; mypy checks typed ones)."""
    if not isinstance(optimizer, OEDOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy OEDOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )


def default_oed_optimizer(bkd: Backend[Array]) -> OEDOptimizerProtocol[Array]:
    """SciPy's trust-constr with SciPy's default options, on ``bkd``'s
    arrays: the run the design solvers make when none is injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd))


@runtime_checkable
class LocalOEDSolverProtocol(Protocol, Generic[Array]):
    """
    Protocol for local OED solvers.

    Solvers combine a criterion with an optimizer to find optimal designs.

    Methods
    -------
    bkd()
        Get the computational backend.
    nvars()
        Number of design variables.
    construct(init_weights)
        Find optimal design weights.
    """

    def bkd(self) -> Backend[Array]:
        """Get the backend used for computations."""
        ...

    def nvars(self) -> int:
        """
        Number of design variables.

        Returns
        -------
        int
            Number of candidate design points.
        """
        ...

    def construct(self, init_weights: Optional[Array] = None) -> Array:
        """
        Find optimal design weights.

        Parameters
        ----------
        init_weights : Array, optional
            Initial design weights. Shape: (nvars, 1)
            If None, uses uniform weights.

        Returns
        -------
        Array
            Optimal design weights. Shape: (nvars, 1)
        """
        ...
