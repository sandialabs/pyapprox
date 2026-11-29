"""The optimizer run the nonlinear expansion fitters make, as they use it.

EntropicFitter, FSDFitter and SSDFitter fit expansion coefficients by
minimizing a loss, unbounded and with at most one nonlinear constraint,
with an optimizer the caller injects (or their fixed default). The
optimizer holds only its options, so one instance serves every fit.
"""

from typing import Generic, Protocol, runtime_checkable

from pyapprox.functions.protocols.constraint import NonlinearConstraintProtocol
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class FitterOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of a coefficient fit, as the fitters read it."""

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
        """The fitted coefficients, shape (nterms, 1)."""
        ...


@runtime_checkable
class FitterOptimizerProtocol(Protocol, Generic[Array]):
    """The run a nonlinear expansion fitter makes: minimize the loss from
    ``start`` under its bounds and constraints."""

    def minimize(
        self,
        formulation: Formulation[Array, Array, NonlinearConstraintProtocol[Array]],
        start: Iterate[Array],
    ) -> FitterOptimizationResultProtocol[Array]: ...


def check_fitter_optimizer(optimizer: FitterOptimizerProtocol[Array]) -> None:
    """Raise TypeError unless ``optimizer`` satisfies FitterOptimizerProtocol
    (for untyped callers; mypy checks typed ones)."""
    if not isinstance(optimizer, FitterOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy FitterOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )


def default_fitter_optimizer(
    bkd: Backend[Array],
) -> FitterOptimizerProtocol[Array]:
    """SciPy's trust-constr with maxiter 1000 and gtol 1e-8, on ``bkd``'s
    arrays: the run the nonlinear expansion fitters make when none is
    injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000, gtol=1e-8)
