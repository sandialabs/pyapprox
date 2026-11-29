"""MSE-based gradient fitter for SUPN.

The default optimizer chains Adam warm-starting with SciPy's trust-constr
using the loss's Hessian products, the two-phase training procedure of
Morrow et al. (2025, Section 4). ROL's truncated-CG trust region with the
paper's parameters is injected by the caller (see
:func:`~pyapprox.surrogates.supn.fitters.rol_parameters.supn_paper_rol_parameter_list`).
"""

from typing import Generic, Optional, Protocol, runtime_checkable

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.adam.backend_adam import BackendAdam
from pyapprox.optimization.minimize.chained.chained import Chained
from pyapprox.optimization.minimize.iteration import IterationCallbackProtocol
from pyapprox.optimization.minimize.result_protocol import OptimizerResultProtocol
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.scipy_trust_constr import ScipyTrustConstr
from pyapprox.surrogates.supn.fitters.results import SUPNFitterResult
from pyapprox.surrogates.supn.losses import SUPNMSELoss
from pyapprox.surrogates.supn.supn import SUPN
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class SUPNOptimizerProtocol(Protocol[Array]):
    """The run the SUPN fitter makes: minimize the loss over the SUPN's
    parameters, from its current ones."""

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
    ) -> OptimizerResultProtocol[Array]: ...


class SUPNMSEFitter(Generic[Array]):
    """MSE-based fitter for SUPN surrogates.

    Minimizes L(theta) = (1/2K) ||f_theta(X) - Y||^2 using gradient-based
    optimization with analytical gradient and Hessian-vector product.

    The default optimizer chains Adam warm-starting (500 iterations, step
    1e-3) with SciPy's trust-constr (at most 1000 iterations) using the
    loss's Hessian products, the two-phase training procedure of Morrow et
    al. (2025, Section 4). Any other run is injected with
    :meth:`set_optimizer`, ROL's with the paper's parameters among them.

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.

    Examples
    --------
    >>> fitter = SUPNMSEFitter(bkd)
    >>> fitter.set_optimizer(
    ...     ScipyTrustConstr(BackendCoordinates(bkd), maxiter=500, gtol=1e-8)
    ... )
    >>> result = fitter.fit(supn, samples, values)
    >>> fitted_supn = result.surrogate()
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd
        self._optimizer: Optional[SUPNOptimizerProtocol[Array]] = None

    def bkd(self) -> Backend[Array]:
        """Return computational backend."""
        return self._bkd

    def set_optimizer(self, optimizer: SUPNOptimizerProtocol[Array]) -> None:
        """Set the run each fit makes, in place of the default.

        Parameters
        ----------
        optimizer : SUPNOptimizerProtocol[Array]
            A run over formulations; it holds no per-fit state, so one
            serves every fit.

        Raises
        ------
        TypeError
            If ``optimizer`` does not satisfy ``SUPNOptimizerProtocol``.
        """
        if not isinstance(optimizer, SUPNOptimizerProtocol):
            raise TypeError(
                "optimizer must satisfy SUPNOptimizerProtocol, got "
                f"{type(optimizer).__name__}"
            )
        self._optimizer = optimizer

    def optimizer(self) -> Optional[SUPNOptimizerProtocol[Array]]:
        """The injected run, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> SUPNOptimizerProtocol[Array]:
        """The run used when none is injected: Adam, then trust-constr."""
        bkd = self._bkd
        return Chained(
            BackendAdam(bkd, lr=1e-3, maxiter=500),
            ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000),
        )

    def fit(
        self,
        surrogate: SUPN[Array],
        samples: Array,
        values: Array,
        bounds: Optional[Array] = None,
    ) -> SUPNFitterResult[Array]:
        """Fit SUPN to data using gradient-based optimization.

        Parameters
        ----------
        surrogate : SUPN[Array]
            The SUPN to fit (provides initial parameters).
        samples : Array
            Training samples. Shape: (nvars, nsamples)
        values : Array
            Training values. Shape: (nqoi, nsamples) or (nsamples,)
        bounds : Array, optional
            Parameter bounds. Shape: (nparams, 2). None leaves the
            parameters unbounded.

        Returns
        -------
        SUPNFitterResult[Array]
            Result containing fitted surrogate and diagnostics.
        """
        if not isinstance(surrogate, SUPN):
            raise TypeError(
                f"SUPNMSEFitter only works with SUPN, got {type(surrogate).__name__}"
            )

        if values.ndim == 1:
            values = self._bkd.reshape(values, (1, -1))

        nvars = surrogate.nvars()
        nqoi = surrogate.nqoi()
        nsamples = samples.shape[1]

        if samples.shape[0] != nvars:
            raise ValueError(
                f"samples has {samples.shape[0]} variables, surrogate expects {nvars}"
            )
        if values.shape[0] != nqoi:
            raise ValueError(f"values has {values.shape[0]} QoIs, surrogate has {nqoi}")
        if values.shape[1] != nsamples:
            raise ValueError(
                f"values has {values.shape[1]} samples, samples has {nsamples}"
            )

        # Create loss function (caches basis matrix)
        loss = SUPNMSELoss(surrogate, samples, values, self._bkd)

        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )

        # Get initial guess from current parameters
        init_guess = surrogate._flatten_params()
        if init_guess.ndim == 1:
            init_guess = self._bkd.reshape(init_guess, (-1, 1))

        # Run optimization
        result = optimizer.minimize(
            Formulation(BackendObjective(loss), bounds), Iterate(init_guess)
        )

        # Extract optimal parameters and create fitted surrogate
        optimal_params = result.optima()
        if optimal_params.ndim == 2:
            optimal_params = optimal_params[:, 0]
        fitted_surrogate = surrogate.with_params(optimal_params)

        # Compute final loss
        final_loss = self._bkd.to_float(loss(optimal_params)[0, 0])

        return SUPNFitterResult(
            surrogate=fitted_surrogate,
            optimizer_result=result,
            final_loss=final_loss,
        )

    def __repr__(self) -> str:
        opt_str = (
            type(self._optimizer).__name__
            if self._optimizer is not None
            else "Chained(Adam+TrustConstr)"
        )
        return f"SUPNMSEFitter(optimizer={opt_str})"
