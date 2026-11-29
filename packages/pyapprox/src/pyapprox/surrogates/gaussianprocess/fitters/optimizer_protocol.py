"""The optimizer run the GP fitters make, as they use it.

Every GP hyperparameter fitter minimizes a loss over the active
hyperparameters under their bounds, from their current values, with an
optimizer the caller injects (or the fitter's fixed default). The
optimizer holds only its options, so one instance serves every fit.
"""

from typing import Generic, Protocol, runtime_checkable

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.util.backends.protocols import Array, Array_co


@runtime_checkable
class GPOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of minimizing a GP loss, as the fitters read it."""

    def fun(self) -> float:
        """The loss at the optimum."""
        ...

    def success(self) -> bool:
        """Whether the optimizer's convergence tests were met."""
        ...

    def message(self) -> str:
        """Why the run ended."""
        ...

    def optima(self) -> Array_co:
        """The optimal active hyperparameters, shape (nactive, 1)."""
        ...


@runtime_checkable
class GPHyperparameterOptimizerProtocol(Protocol, Generic[Array]):
    """The run a GP fitter makes: minimize the loss of ``formulation``
    from ``start``, a column of the active hyperparameters."""

    def minimize(
        self, formulation: Formulation[Array, Array], start: Iterate[Array]
    ) -> GPOptimizationResultProtocol[Array]: ...


def check_gp_optimizer(optimizer: GPHyperparameterOptimizerProtocol[Array]) -> None:
    """Raise TypeError unless ``optimizer`` satisfies
    GPHyperparameterOptimizerProtocol (for untyped callers; mypy checks
    typed ones)."""
    if not isinstance(optimizer, GPHyperparameterOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy GPHyperparameterOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )
