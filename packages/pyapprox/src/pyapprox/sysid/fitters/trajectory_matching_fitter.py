"""Trajectory matching fitter for dynamical systems surrogates.

Fits a learned function F_eta by minimizing trajectory MSE:
    L(eta) = (1/2sigma^2) sum_k sum_i ||y_k(t_i; eta) - obs_k(t_i)||^2

The loss is minimized by an optimizer the caller injects (or the
default); the optimizer holds only its options, so one instance serves
every fit.
"""

from typing import Generic, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from pyapprox.ode.stepping_methods import SteppingMethodProtocol
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.result_protocol import (
    OptimizerResultProtocol,
)
from pyapprox.sysid.batched_ode_residual import (
    BatchedBoundODEResidual,
)
from pyapprox.sysid.losses.trajectory_matching import (
    TrajectoryMatchingLoss,
)
from pyapprox.sysid.protocols import (
    LearnedFunctionProtocol,
)
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class TrajectoryMatchingOptimizerProtocol(Protocol[Array]):
    """The run the trajectory-matching fitter makes: minimize the loss over
    the learned function's parameters, within their bounds, from their
    current values."""

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array],
    ) -> OptimizerResultProtocol[Array]: ...


def default_trajectory_matching_optimizer(
    bkd: Backend[Array],
) -> TrajectoryMatchingOptimizerProtocol[Array]:
    """SciPy's trust-constr with maxiter 1000, on ``bkd``'s arrays: the run
    the fitter makes when none is injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000)


class TrajectoryMatchingFitResult(Generic[Array]):
    """Result of trajectory matching fitting.

    Parameters
    ----------
    surrogate : LearnedFunctionProtocol[Array]
        Fitted surrogate with optimized parameters.
    optimizer_result : OptimizerResultProtocol[Array]
        Raw optimizer result.
    final_loss : float
        Loss value at optimized parameters.
    """

    def __init__(
        self,
        surrogate: LearnedFunctionProtocol[Array],
        optimizer_result: OptimizerResultProtocol[Array],
        final_loss: float,
    ) -> None:
        self._surrogate = surrogate
        self._optimizer_result = optimizer_result
        self._final_loss = final_loss

    def surrogate(self) -> LearnedFunctionProtocol[Array]:
        return self._surrogate

    def optimizer_result(self) -> OptimizerResultProtocol[Array]:
        return self._optimizer_result

    def final_loss(self) -> float:
        return self._final_loss


class TrajectoryMatchingFitter(Generic[Array]):
    """Fits a learned function by minimizing trajectory MSE via adjoint gradients.

    The user controls the ODE pipeline: the wrapper, the stepping method
    (its tableau or multistep coefficients and, for an implicit method,
    its nonlinear solver) and the time grid; the fitter builds the loss
    and runs the optimizer.

    Parameters
    ----------
    wrapper : BatchedBoundODEResidual[Array]
        ODE residual wrapping the learned function.
    method : SteppingMethodProtocol
        The time-stepping method, bound to the wrapper's system.
    times : sequence of float
        The step boundaries :math:`t_0 < \\dots < t_N`; observations are
        indexed by these stored times.
    noise_std : float
        Observation noise standard deviation for MSE scaling.

    Examples
    --------
    >>> wrapper = BatchedBoundODEResidual(expansion, n_dynamic=2, mu_batch=mu)
    >>> times = [0.01 * n for n in range(31)]
    >>> fitter = TrajectoryMatchingFitter(wrapper, RungeKutta(forward_euler()), times)
    >>> fitter.set_optimizer(
    ...     ScipyTrustConstr(BackendCoordinates(bkd), maxiter=200, gtol=1e-10)
    ... )
    >>> result = fitter.fit(init_states, observations)
    >>> fitted = result.surrogate()
    """

    def __init__(
        self,
        wrapper: BatchedBoundODEResidual[Array],
        method: SteppingMethodProtocol[Array, Array],
        times: Sequence[float],
        noise_std: float = 1.0,
    ) -> None:
        self._wrapper = wrapper
        self._method = method
        self._times = list(times)
        self._noise_std = noise_std
        self._bkd = wrapper.bkd()
        self._optimizer: Optional[TrajectoryMatchingOptimizerProtocol[Array]] = None

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def set_optimizer(
        self, optimizer: TrajectoryMatchingOptimizerProtocol[Array]
    ) -> None:
        """Set the run each fit makes, in place of the default.

        Parameters
        ----------
        optimizer : TrajectoryMatchingOptimizerProtocol[Array]
            A run over formulations, e.g. ``ScipyTrustConstr``; it holds no
            per-fit state, so one serves every fit.

        Raises
        ------
        TypeError
            If ``optimizer`` does not satisfy
            :class:`TrajectoryMatchingOptimizerProtocol`.
        """
        if not isinstance(optimizer, TrajectoryMatchingOptimizerProtocol):
            raise TypeError(
                "optimizer must satisfy TrajectoryMatchingOptimizerProtocol, got "
                f"{type(optimizer).__name__}"
            )
        self._optimizer = optimizer

    def optimizer(self) -> Optional[TrajectoryMatchingOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> TrajectoryMatchingOptimizerProtocol[Array]:
        """The run made when none is injected: SciPy's trust-constr with
        maxiter 1000."""
        return default_trajectory_matching_optimizer(self._bkd)

    def fit(
        self,
        init_states: Array,
        observations: Array,
        obs_tuples: Optional[List[Tuple[int, Array]]] = None,
        bounds: Optional[Array] = None,
    ) -> TrajectoryMatchingFitResult[Array]:
        """Fit learned function to trajectory observations.

        Parameters
        ----------
        init_states : Array
            Initial states for batched trajectories. Shape: (n_dynamic*k,)
        observations : Array
            Target observations. Shape: (nobs,). If obs_tuples is None,
            assumes all states observed at all times and nobs = nstates*ntimes.
        obs_tuples : Optional[List[Tuple[int, Array]]]
            Observation specification: list of (state_idx, time_indices).
            If None, observes all states at all stored times.
        bounds : Optional[Array]
            Parameter bounds. Shape: (nparams, 2). If None, unbounded.

        Returns
        -------
        TrajectoryMatchingFitResult[Array]
            Result containing fitted surrogate and optimization metadata.
        """
        nstates = init_states.shape[0]
        if obs_tuples is None:
            obs_time_indices = self._bkd.arange(len(self._times))
            obs_tuples = [(i, obs_time_indices) for i in range(nstates)]

        loss = TrajectoryMatchingLoss(
            wrapper=self._wrapper,
            method=self._method,
            times=self._times,
            init_states=init_states,
            obs_tuples=obs_tuples,
            observations=observations,
            noise_std=self._noise_std,
        )

        nparams = self._wrapper.nparams()

        if bounds is None:
            bounds = self._bkd.hstack(
                [
                    self._bkd.full((nparams, 1), -np.inf),
                    self._bkd.full((nparams, 1), np.inf),
                ]
            )

        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )
        init_guess = self._bkd.reshape(self._wrapper.get_param(), (nparams, 1))

        result = optimizer.minimize(
            Formulation(BackendObjective(loss), bounds), Iterate(init_guess)
        )

        optimal_params = result.optima()
        if optimal_params.ndim == 2:
            optimal_params = optimal_params[:, 0]

        self._wrapper.set_param(optimal_params)

        return TrajectoryMatchingFitResult(
            surrogate=self._wrapper.learned_function(),
            optimizer_result=result,
            final_loss=result.fun(),
        )
