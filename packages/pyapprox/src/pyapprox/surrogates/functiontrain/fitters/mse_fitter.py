"""MSE-based gradient fitter for FunctionTrain.

Uses gradient-based optimization to minimize MSE loss, with an injected
stateless optimizer opening points of :class:`FunctionTrainMSEObjective`.
"""

from typing import Generic, Optional

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.surrogates.functiontrain.fitters.optimizer_protocol import (
    FTFitterOptimizerProtocol,
    check_ft_fitter_optimizer,
    default_ft_fitter_optimizer,
)
from pyapprox.surrogates.functiontrain.fitters.results import (
    MSEFitterResult,
)
from pyapprox.surrogates.functiontrain.functiontrain import FunctionTrain
from pyapprox.surrogates.functiontrain.losses import (
    FunctionTrainMSELoss,
    FunctionTrainMSEObjective,
)
from pyapprox.util.backends.protocols import Array, Backend


class MSEFitter(Generic[Array]):
    """MSE-based gradient fitter for FunctionTrain.

    Minimizes the mean squared error loss using gradient-based optimization:

        Loss = (1/2n) sum_i ||y_i - f(x_i)||^2

    Each optimizer point evaluates the train once for the loss and its
    gradient (:class:`FunctionTrainMSEObjective`).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    optimizer : FTFitterOptimizerProtocol[Array], optional
        The run that minimizes the loss; it holds only options, so one
        instance serves every fit. If None, :meth:`default_optimizer`
        (trust-constr, at most 1000 iterations) is used.

    Raises
    ------
    TypeError
        If ``optimizer`` does not satisfy FTFitterOptimizerProtocol.

    Examples
    --------
    >>> from pyapprox.optimization.minimize.scipy.coordinates import (
    ...     BackendCoordinates,
    ... )
    >>> from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
    ...     ScipyTrustConstr,
    ... )
    >>> optimizer = ScipyTrustConstr(BackendCoordinates(bkd), maxiter=500, gtol=1e-8)
    >>> fitter = MSEFitter(bkd, optimizer=optimizer)
    >>> result = fitter.fit(ft, samples, values)
    >>> fitted_ft = result.surrogate()
    """

    def __init__(
        self,
        bkd: Backend[Array],
        optimizer: Optional[FTFitterOptimizerProtocol[Array]] = None,
    ):
        if optimizer is not None:
            check_ft_fitter_optimizer(optimizer)
        self._bkd = bkd
        self._optimizer = optimizer

    def bkd(self) -> Backend[Array]:
        """Return computational backend."""
        return self._bkd

    def optimizer(self) -> Optional[FTFitterOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> FTFitterOptimizerProtocol[Array]:
        """The run used when none is injected: trust-constr, at most 1000
        iterations."""
        return default_ft_fitter_optimizer(self._bkd)

    def fit(
        self,
        surrogate: FunctionTrain[Array],
        samples: Array,
        values: Array,
        bounds: Optional[Array] = None,
    ) -> MSEFitterResult[Array]:
        """Fit FunctionTrain to data using gradient-based optimization.

        Parameters
        ----------
        surrogate : FunctionTrain[Array]
            The FunctionTrain to fit.
        samples : Array
            Training samples. Shape: (nvars, nsamples)
        values : Array
            Training values. Shape: (nqoi, nsamples) or (nsamples,)
        bounds : Optional[Array]
            Parameter bounds. Shape: (nparams, 2).
            If None, the parameters are unbounded.

        Returns
        -------
        MSEFitterResult[Array]
            Result containing fitted surrogate and diagnostics.

        Raises
        ------
        TypeError
            If surrogate is not a FunctionTrain.
        ValueError
            If dimensions don't match.
        """
        # Validate input type
        if not isinstance(surrogate, FunctionTrain):
            raise TypeError(
                f"MSEFitter only works with FunctionTrain, "
                f"got {type(surrogate).__name__}"
            )

        # Normalize values shape
        if values.ndim == 1:
            values = self._bkd.reshape(values, (1, -1))

        # Validate dimensions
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

        nparams = surrogate.nparams()

        # Handle case with no trainable parameters: nothing to optimize
        if nparams == 0:
            loss_fn = FunctionTrainMSELoss(surrogate, samples, values, self._bkd)
            init_params = self._bkd.zeros((0, 1))
            final_loss = self._bkd.to_float(loss_fn(init_params)[0, 0])
            return MSEFitterResult(
                surrogate=surrogate,
                optimizer_result=OptimizerResult(
                    init_params,
                    final_loss,
                    True,
                    message="No parameters to optimize",
                    nit=0,
                ),
                final_loss=final_loss,
            )

        objective = FunctionTrainMSEObjective(surrogate, samples, values, self._bkd)
        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )

        # Start from the surrogate's current parameters
        init_guess = self._bkd.reshape(surrogate._flatten_params(), (-1, 1))
        result = optimizer.minimize(Formulation(objective, bounds), Iterate(init_guess))

        fitted_surrogate = surrogate.with_params(self._bkd.flatten(result.optima()))
        return MSEFitterResult(
            surrogate=fitted_surrogate,
            optimizer_result=result,
            final_loss=result.fun(),
        )

    def __repr__(self) -> str:
        opt_str = (
            type(self._optimizer).__name__
            if self._optimizer is not None
            else "trust-constr (default)"
        )
        return f"MSEFitter(optimizer={opt_str})"
