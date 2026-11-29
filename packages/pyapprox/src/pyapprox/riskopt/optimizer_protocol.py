"""The optimizer run the risk-measure optimizers make, as they use them.

AVaROptimizer and MinimaxOptimizer turn a risk-measure problem into a
smooth constrained one over slack and original variables, then minimize
it under bounds and linear or nonlinear constraints with an optimizer
the caller injects (or their fixed default). The optimizer holds only its
options, so one instance serves every solve.
"""

from typing import Generic, Protocol, Union, runtime_checkable

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.protocols import (
    LinearConstraintProtocol,
)
from pyapprox.util.backends.protocols import Array, Array_co, Backend

RiskConstraint = Union[
    NonlinearConstraintProtocol[Array], LinearConstraintProtocol[Array]
]
"""A constraint of the transformed problem: the risk measure's own
constraint, or a caller's constraint padded for the slack variables."""


@runtime_checkable
class RiskOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of a risk-measure solve, as its callers read it."""

    def fun(self) -> float:
        """The objective at the optimum."""
        ...

    def success(self) -> bool:
        """Whether the optimizer's convergence tests were met."""
        ...

    def message(self) -> str:
        """Why the run ended."""
        ...

    def optima(self) -> Array_co:
        """The optimum over slack and original variables, shape (nvars, 1)."""
        ...


@runtime_checkable
class RiskOptimizerProtocol(Protocol, Generic[Array]):
    """The run a risk-measure optimizer makes: minimize the transformed
    objective from ``start`` under its bounds and constraints."""

    def minimize(
        self,
        formulation: Formulation[Array, Array, RiskConstraint[Array]],
        start: Iterate[Array],
    ) -> RiskOptimizationResultProtocol[Array]: ...


def check_risk_optimizer(optimizer: RiskOptimizerProtocol[Array]) -> None:
    """Raise TypeError unless ``optimizer`` satisfies RiskOptimizerProtocol
    (for untyped callers; mypy checks typed ones)."""
    if not isinstance(optimizer, RiskOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy RiskOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )


def default_risk_optimizer(bkd: Backend[Array]) -> RiskOptimizerProtocol[Array]:
    """SciPy's trust-constr with SciPy's default options, on ``bkd``'s
    arrays: the run the risk-measure optimizers make when none is
    injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd))
