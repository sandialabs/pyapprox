"""Fitter for variational inference via ELBO optimization.

Encapsulates the optimize-and-push pattern: extract bounds from the
variational distribution's hyp_list, bind an optimizer, minimize,
and push optimal params back into the distribution.
"""

from typing import Generic, Optional, Protocol, Self, runtime_checkable

from pyapprox.inverse.variational.elbo import ELBOObjective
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

    def optima(self) -> Array_co:
        """Return the optimal parameters. Shape: (nvars, 1)"""
        ...


@runtime_checkable
class VIOptimizerProtocol(Protocol, Generic[Array]):
    """An optimizer template the fitter copies, binds and runs per fit."""

    def copy(self) -> Self:
        """Return an unbound copy with the same options."""
        ...

    def bind(self, objective: ELBOObjective[Array], bounds: Array) -> Self:
        """Bind to an objective and bounds of shape (nvars, 2)."""
        ...

    def minimize(self, init_guess: Array) -> VIOptimizationResultProtocol[Array]:
        """Minimize from an initial guess of shape (nvars, 1)."""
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
        Pre-configured optimizer template. It is cloned via ``.copy()``
        for each ``fit()`` call to avoid shared state.

    Examples
    --------
    >>> from pyapprox.optimization.minimize.scipy.trust_constr import (
    ...     ScipyTrustConstrOptimizer,
    ... )
    >>> opt = ScipyTrustConstrOptimizer(maxiter=500, gtol=1e-8)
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
    ) -> VIFitResult[Array]:
        """Minimize the ELBO and push optimal params into the distribution.

        Parameters
        ----------
        elbo : ELBOObjective[Array]
            The ELBO objective to minimize.
        init_guess : Optional[Array]
            Initial guess for variational parameters, shape
            ``(nvars, 1)``. If None, uses zeros.

        Returns
        -------
        VIFitResult[Array]
            Result containing negative ELBO, parameters, and
            optimization metadata.
        """
        if init_guess is None:
            init_guess = self._bkd.zeros((elbo.nvars(), 1))
        initial_params = self._bkd.array(init_guess)

        bounds = elbo.bounds()

        optimizer = self._optimizer.copy()
        optimizer.bind(elbo, bounds)
        opt_result = optimizer.minimize(init_guess)

        # Push optimal params into the variational distribution
        elbo(opt_result.optima())

        return VIFitResult(
            neg_elbo=opt_result.fun(),
            initial_params=initial_params,
            optimized_params=opt_result.optima(),
            optimization_result=opt_result,
        )
