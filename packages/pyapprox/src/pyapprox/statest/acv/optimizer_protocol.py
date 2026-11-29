"""The optimizer run ACV allocation makes, as it uses it.

An optimization-based allocation minimizes one objective over the partition
ratios, under bounds and the partition constraint, with an optimizer the
caller injects (or the allocator's default). The optimizer holds only its
options, so one instance serves every allocation.
"""

from typing import Generic, Protocol, Union, runtime_checkable

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.constraints.protocols import (
    LinearConstraintProtocol,
)
from pyapprox.util.backends.protocols import Array, Array_co

AllocationConstraint = Union[
    NonlinearConstraintProtocol[Array], LinearConstraintProtocol[Array]
]
"""The constraint an allocation hands the optimizer: the partition
constraint, nonlinear in the partition ratios."""


@runtime_checkable
class ACVOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of an allocation solve, as the allocator reads it."""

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
        """The optimal partition ratios, shape (nmodels - 1, 1)."""
        ...


@runtime_checkable
class ACVAllocationOptimizerProtocol(Protocol, Generic[Array]):
    """The run an allocation makes: minimize the formulation's objective
    from ``start`` under its bounds and constraint."""

    def minimize(
        self,
        formulation: Formulation[Array, Array, AllocationConstraint[Array]],
        start: Iterate[Array],
    ) -> ACVOptimizationResultProtocol[Array]: ...


def check_allocation_optimizer(
    optimizer: ACVAllocationOptimizerProtocol[Array],
) -> None:
    """Raise TypeError unless ``optimizer`` satisfies
    ACVAllocationOptimizerProtocol (for untyped callers; mypy checks typed
    ones)."""
    if not isinstance(optimizer, ACVAllocationOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy ACVAllocationOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )
