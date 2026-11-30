"""Optimizer-based fitter for flow matching.

Iteratively optimizes the VF coefficients by minimizing the CFM loss
via an optimizer the caller injects (or the default). The optimizer holds
only its options, so one instance serves every fit.
"""

import copy
from typing import Generic, Optional, Protocol, runtime_checkable

from pyapprox.generative.flowmatching.fitters.results import (
    FlowMatchingFitResult,
)
from pyapprox.generative.flowmatching.objective import (
    FlowMatchingObjective,
)
from pyapprox.generative.flowmatching.protocols import (
    ParameterizedVFProtocol,
    ProbabilityPathProtocol,
    TimeWeightProtocol,
)
from pyapprox.generative.flowmatching.quad_data import (
    FlowMatchingQuadData,
)
from pyapprox.generative.flowmatching.time_weight import UniformWeight
from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.util.backends.protocols import Array, Array_co, Backend


@runtime_checkable
class OptimizableVFProtocol(ParameterizedVFProtocol[Array], Protocol):
    """A vector field the fitter optimizes: its active coefficients
    through ``hyp_list()``, and itself a function, the fitted surrogate."""

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        ...

    def nvars(self) -> int:
        """Return the input dimension."""
        ...

    def nqoi(self) -> int:
        """Return the output dimension."""
        ...


@runtime_checkable
class FlowMatchingRunResultProtocol(Protocol, Generic[Array_co]):
    """The result of a flow-matching fit run, as the fitter reads it."""

    def optima(self) -> Array_co:
        """The fitted active coefficients, shape (nactive, 1)."""
        ...


@runtime_checkable
class FlowMatchingOptimizerProtocol(Protocol, Generic[Array]):
    """The run the fitter makes: minimize the CFM loss over the active
    coefficients, within their bounds, from ``start``."""

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array],
    ) -> FlowMatchingRunResultProtocol[Array]: ...


def default_flow_matching_optimizer(
    bkd: Backend[Array],
) -> FlowMatchingOptimizerProtocol[Array]:
    """SciPy's trust-constr with maxiter 1000, on ``bkd``'s arrays: the run
    the fitter makes when none is injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000)


class OptimizerFitter(Generic[Array]):
    """Iterative optimization fitter for flow matching.

    Deep-clones the VF, creates a FlowMatchingObjective and minimizes it
    with the optimizer.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    optimizer : FlowMatchingOptimizerProtocol[Array], optional
        The run that minimizes the loss; options (iterations, tolerances)
        belong to it. None uses :meth:`default_optimizer`.

    Raises
    ------
    TypeError
        If ``optimizer`` does not satisfy
        :class:`FlowMatchingOptimizerProtocol`.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        optimizer: Optional[FlowMatchingOptimizerProtocol[Array]] = None,
    ) -> None:
        if optimizer is not None and not isinstance(
            optimizer, FlowMatchingOptimizerProtocol
        ):
            raise TypeError(
                "optimizer must satisfy FlowMatchingOptimizerProtocol, got "
                f"{type(optimizer).__name__}"
            )
        self._bkd = bkd
        self._optimizer = optimizer

    def bkd(self) -> Backend[Array]:
        """Return the computational backend."""
        return self._bkd

    def optimizer(self) -> Optional[FlowMatchingOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> FlowMatchingOptimizerProtocol[Array]:
        """The run made when none is injected: SciPy's trust-constr with
        maxiter 1000."""
        return default_flow_matching_optimizer(self._bkd)

    def fit(
        self,
        vf: OptimizableVFProtocol[Array],
        path: ProbabilityPathProtocol[Array],
        quad_data: FlowMatchingQuadData[Array],
        time_weight: Optional[TimeWeightProtocol[Array]] = None,
    ) -> FlowMatchingFitResult[Array]:
        """Fit a vector field via iterative optimization.

        Parameters
        ----------
        vf : OptimizableVFProtocol[Array]
            Vector field to fit, e.g. a BasisExpansion. Deep-cloned
            internally.
        path : ProbabilityPathProtocol[Array]
            Probability path defining interpolation.
        quad_data : FlowMatchingQuadData[Array]
            Pre-assembled quadrature data.
        time_weight : TimeWeightProtocol[Array], optional
            Time-dependent weight. Defaults to uniform.

        Returns
        -------
        FlowMatchingFitResult[Array]
            Result containing the fitted VF and training loss.
        """
        bkd = self._bkd
        fitted_vf = copy.deepcopy(vf)

        objective = FlowMatchingObjective(fitted_vf, path, quad_data, bkd, time_weight)

        bounds = fitted_vf.hyp_list().get_active_bounds()
        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )

        init_guess = fitted_vf.hyp_list().get_active_values()
        if len(init_guess.shape) == 1:
            init_guess = bkd.reshape(init_guess, (-1, 1))

        opt_result = optimizer.minimize(
            Formulation(BackendObjective(objective), bounds), Iterate(init_guess)
        )

        optimal_params = opt_result.optima()
        if len(optimal_params.shape) == 2:
            optimal_params = optimal_params[:, 0]
        fitted_vf.hyp_list().set_active_values(optimal_params)
        fitted_vf.sync_params()

        tw = time_weight if time_weight is not None else UniformWeight(bkd)
        qd = quad_data
        t, x0, x1 = qd.t(), qd.x0(), qd.x1()
        x_t = path.interpolate(t, x0, x1)
        u_t = path.target_field(t, x0, x1)
        c = qd.c()
        if c is not None:
            vf_input = bkd.vstack([t, x_t, c])
        else:
            vf_input = bkd.vstack([t, x_t])
        v_t = fitted_vf(vf_input)
        diff = v_t - u_t
        w_t = tw(t)
        pointwise = bkd.sum(diff * diff, axis=0)
        final_loss = bkd.to_float(bkd.sum(qd.weights() * w_t[0, :] * pointwise))

        return FlowMatchingFitResult(
            surrogate=fitted_vf,
            training_loss=final_loss,
        )
