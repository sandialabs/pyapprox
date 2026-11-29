"""Fitter for variational inference via ELBO optimization.

Encapsulates the optimize-and-push pattern: extract bounds from the
variational distribution's hyp_list, minimize the ELBO under them with an
injected optimizer, and push optimal params back into the distribution.
"""

from typing import Generic, Optional, Protocol, runtime_checkable

from pyapprox.inverse.variational.elbo import ELBOObjective
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import StopTestProtocol
from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class VIOptimizationResultProtocol(Protocol, Generic[Array_co]):
    """The result of minimizing an ELBO, as the fitter reads it."""

    def fun(self) -> float:
        """Return the objective value at the optimum."""
        ...

    def success(self) -> bool:
        """Return whether the optimization succeeded."""
        ...

    def message(self) -> str:
        """Return why the run ended (a stop test's ending says so)."""
        ...

    def optima(self) -> Array_co:
        """Return the optimal parameters. Shape: (nvars, 1)"""
        ...


@runtime_checkable
class VIOptimizerProtocol(Protocol, Generic[Array]):
    """The run the fitter makes: minimize the negative ELBO under the
    variational parameters' bounds, of shape (nvars, 2). It holds no
    per-fit state, so one serves every fit."""

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array],
        *,
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> VIOptimizationResultProtocol[Array]:
        """Minimize from ``start``, a point of shape (nvars, 1); ``stop``,
        when given, can end the run after any iteration."""
        ...


class VIFitResult(Generic[Array]):
    """Result from variational inference fitting.

    Parameters
    ----------
    neg_elbo : float
        Negative ELBO at the optimal parameters.
    initial_params : Array
        Variational parameters before optimization, shape ``(nvars, 1)``.
    optimized_params : Array
        Variational parameters after optimization, shape ``(nvars, 1)``.
    optimization_result : VIOptimizationResultProtocol[Array]
        The raw optimization result.
    """

    def __init__(
        self,
        neg_elbo: float,
        initial_params: Array,
        optimized_params: Array,
        optimization_result: VIOptimizationResultProtocol[Array],
    ) -> None:
        self._neg_elbo = neg_elbo
        self._initial_params = initial_params
        self._optimized_params = optimized_params
        self._opt_result = optimization_result

    def neg_elbo(self) -> float:
        """Return negative ELBO at the optimum."""
        return self._neg_elbo

    def initial_params(self) -> Array:
        """Return variational parameters before optimization."""
        return self._initial_params

    def optimized_params(self) -> Array:
        """Return variational parameters after optimization."""
        return self._optimized_params

    def optimization_result(self) -> VIOptimizationResultProtocol[Array]:
        """Return the raw optimization result."""
        return self._opt_result

    def __repr__(self) -> str:
        return (
            f"VIFitResult(neg_elbo={self._neg_elbo:.4f}, "
            f"success={self._opt_result.success()})"
        )


class VariationalFitter(Generic[Array]):
    """Fitter for variational inference via ELBO optimization.

    Encapsulates the optimize-and-push pattern for variational
    distributions. Accepts a pre-constructed ELBOObjective and
    minimizes it using a configurable optimizer.

    The variational distribution held by the ELBO is modified in-place
    (parameters pushed via ``elbo(result.optima())``), so the caller's
    reference to the var_dist reflects the fitted state after ``fit()``.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    optimizer : VIOptimizerProtocol[Array]
        The run each ``fit()`` makes.

    Examples
    --------
    >>> from pyapprox.optimization.minimize.scipy.coordinates import (
    ...     BackendCoordinates,
    ... )
    >>> from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ...     ScipyTrustConstr,
    ... )
    >>> opt = ScipyTrustConstr(BackendCoordinates(bkd), maxiter=500, gtol=1e-8)
    >>> fitter = VariationalFitter(bkd, opt)
    >>> result = fitter.fit(elbo, init_guess=my_guess)
    >>> print(result.neg_elbo())
    """

    def __init__(
        self,
        bkd: Backend[Array],
        optimizer: VIOptimizerProtocol[Array],
    ) -> None:
        if not isinstance(optimizer, VIOptimizerProtocol):
            raise TypeError(
                "optimizer must satisfy VIOptimizerProtocol, got "
                f"{type(optimizer).__name__}"
            )
        self._bkd = bkd
        self._optimizer = optimizer

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def fit(
        self,
        elbo: ELBOObjective[Array],
        init_guess: Optional[Array] = None,
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> VIFitResult[Array]:
        """Minimize the ELBO and push optimal params into the distribution.

        Parameters
        ----------
        elbo : ELBOObjective[Array]
            The ELBO objective to minimize.
        init_guess : Optional[Array]
            Initial guess for variational parameters, shape
            ``(nvars, 1)``. If None, uses zeros.
        stop : Optional[StopTestProtocol[Array]]
            A stop test that can end the fit early, e.g.
            ``VIConvergenceStopTest(monitor)``; the result then reports
            ``success`` False and a message naming the stop test.

        Returns
        -------
        VIFitResult[Array]
            Result containing negative ELBO, parameters, and
            optimization metadata.
        """
        if init_guess is None:
            init_guess = self._bkd.zeros((elbo.nvars(), 1))
        initial_params = self._bkd.array(init_guess)

        opt_result = self._optimizer.minimize(
            Formulation(BackendObjective(elbo), elbo.bounds()),
            Iterate(init_guess),
            stop=stop,
        )

        # Push optimal params into the variational distribution
        elbo(opt_result.optima())

        return VIFitResult(
            neg_elbo=opt_result.fun(),
            initial_params=initial_params,
            optimized_params=opt_result.optima(),
            optimization_result=opt_result,
        )
