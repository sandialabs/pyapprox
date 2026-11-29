"""The optimizer run GroupACV allocation makes, as it uses it.

Both directions of allocation (a criterion under a budget, cost under an
accuracy requirement) minimize one objective over per-partition sample
counts, in the configured variable space, under bounds and one linear or
nonlinear constraint, with an optimizer the caller injects (or the
allocator's fixed default). The optimizer holds only its options, so one
instance serves every allocation.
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
"""The constraint an allocation hands the optimizer: the budget or
accuracy constraint, as a linear constraint when it is affine in the
optimizer's variables."""


@runtime_checkable
class GroupACVOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of an allocation solve, as the allocators read it."""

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
        """The optimum in the optimizer's variables, shape (nvars, 1)."""
        ...


@runtime_checkable
class GroupACVAllocationOptimizerProtocol(Protocol, Generic[Array]):
    """The run an allocation makes: minimize the formulation's objective
    from ``start`` under its bounds and constraint."""

    def minimize(
        self,
        formulation: Formulation[Array, Array, AllocationConstraint[Array]],
        start: Iterate[Array],
    ) -> GroupACVOptimizationResultProtocol[Array]: ...


def check_allocation_optimizer(
    optimizer: GroupACVAllocationOptimizerProtocol[Array],
) -> None:
    """Raise TypeError unless ``optimizer`` satisfies
    GroupACVAllocationOptimizerProtocol (for untyped callers; mypy checks
    typed ones)."""
    if not isinstance(optimizer, GroupACVAllocationOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy GroupACVAllocationOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )
