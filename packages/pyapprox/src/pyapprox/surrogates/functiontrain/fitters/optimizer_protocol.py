"""The optimizer run the FunctionTrain MSE fitter makes, as it uses it.

MSEFitter fits a train's parameters by minimizing the MSE loss under
optional bounds, with an optimizer the caller injects (or its fixed
default). The optimizer holds only its options, so one instance serves
every fit.
"""

from typing import Generic, Never, Protocol, runtime_checkable

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class FTFitterOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of a parameter fit, as the fitter reads it."""

    def fun(self) -> float:
        """The loss at the optimum."""
        ...

    def success(self) -> bool:
        """Whether the optimizer's convergence tests were met."""
        ...

    def message(self) -> str:
        """Why the run ended."""
        ...

    def nit(self) -> int:
        """The number of iterations made."""
        ...

    def optima(self) -> Array_co:
        """The fitted parameters, shape (nparams, 1)."""
        ...


@runtime_checkable
class FTFitterOptimizerProtocol(Protocol, Generic[Array]):
    """The run the MSE fitter makes: minimize the loss from ``start`` under
    the formulation's bounds (it has no constraints)."""

    def minimize(
        self,
        formulation: Formulation[Array, Array, Never],
        start: Iterate[Array],
    ) -> FTFitterOptimizationResultProtocol[Array]: ...


def check_ft_fitter_optimizer(optimizer: FTFitterOptimizerProtocol[Array]) -> None:
    """Raise TypeError unless ``optimizer`` satisfies FTFitterOptimizerProtocol
    (for untyped callers; mypy checks typed ones)."""
    if not isinstance(optimizer, FTFitterOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy FTFitterOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )


def default_ft_fitter_optimizer(
    bkd: Backend[Array],
) -> FTFitterOptimizerProtocol[Array]:
    """SciPy's trust-constr with maxiter 1000, on ``bkd``'s arrays: the run
    the MSE fitter makes when none is injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000)
