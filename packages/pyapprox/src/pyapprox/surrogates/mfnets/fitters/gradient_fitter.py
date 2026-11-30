"""Gradient-based fitter for MFNet.

Minimizes the negative log-likelihood loss over all active
hyperparameters with an optimizer the caller injects (or the default).
The optimizer holds only its options, so one instance serves every fit.
"""

from typing import Generic, List, Optional, Protocol, runtime_checkable

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.result_protocol import OptimizerResultProtocol
from pyapprox.surrogates.mfnets.fitters.results import (
    MFNetGradientFitResult,
)
from pyapprox.surrogates.mfnets.losses import (
    MFNetNegLogLikelihoodLoss,
)
from pyapprox.surrogates.mfnets.network import MFNet
from pyapprox.util.backends.protocols import Array, Backend


@runtime_checkable
class MFNetOptimizerProtocol(Protocol[Array]):
    """The run the MFNet gradient fitter makes: minimize the loss over the
    active hyperparameters, within their bounds, from their current
    values."""

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array],
    ) -> OptimizerResultProtocol[Array]: ...


def check_mfnet_optimizer(optimizer: MFNetOptimizerProtocol[Array]) -> None:
    """Raise TypeError unless ``optimizer`` satisfies MFNetOptimizerProtocol
    (for untyped callers; mypy checks typed ones)."""
    if not isinstance(optimizer, MFNetOptimizerProtocol):
        raise TypeError(
            "optimizer must satisfy MFNetOptimizerProtocol, got "
            f"{type(optimizer).__name__}"
        )


def default_mfnet_optimizer(bkd: Backend[Array]) -> MFNetOptimizerProtocol[Array]:
    """SciPy's trust-constr with maxiter 1000, on ``bkd``'s arrays: the run
    the MFNet gradient fitter makes when none is injected."""
    from pyapprox.optimization.minimize.scipy.coordinates import (
        BackendCoordinates,
    )
    from pyapprox.optimization.minimize.scipy.scipy_trust_constr import (
        ScipyTrustConstr,
    )

    return ScipyTrustConstr(BackendCoordinates(bkd), maxiter=1000)


class MFNetGradientFitter(Generic[Array]):
    """Gradient-based fitter for MFNet surrogates.

    Minimizes the negative log-likelihood loss with the injected optimizer
    (default: SciPy's trust-constr, at most 1000 iterations, with the
    loss's own derivatives where it declares them).

    Parameters
    ----------
    bkd : Backend[Array]
        Computational backend.
    optimizer : MFNetOptimizerProtocol, optional
        The run each fit makes; options (iterations, tolerances) belong to
        it. None uses :meth:`default_optimizer`.

    Raises
    ------
    TypeError
        If ``optimizer`` does not satisfy :class:`MFNetOptimizerProtocol`.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        optimizer: Optional[MFNetOptimizerProtocol[Array]] = None,
    ) -> None:
        if optimizer is not None:
            check_mfnet_optimizer(optimizer)
        self._bkd = bkd
        self._optimizer = optimizer

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def set_optimizer(self, optimizer: MFNetOptimizerProtocol[Array]) -> None:
        """Set the run each fit makes, in place of the default.

        Raises
        ------
        TypeError
            If ``optimizer`` does not satisfy :class:`MFNetOptimizerProtocol`.
        """
        check_mfnet_optimizer(optimizer)
        self._optimizer = optimizer

    def optimizer(self) -> Optional[MFNetOptimizerProtocol[Array]]:
        """The injected optimizer, or None when the default is used."""
        return self._optimizer

    def default_optimizer(self) -> MFNetOptimizerProtocol[Array]:
        """The run made when none is injected: SciPy's trust-constr with
        maxiter 1000."""
        return default_mfnet_optimizer(self._bkd)

    def fit(
        self,
        network: MFNet[Array],
        train_samples_per_node: List[Array],
        train_values_per_node: List[Array],
    ) -> MFNetGradientFitResult[Array]:
        """Fit the MFNet by minimizing negative log-likelihood.

        Parameters
        ----------
        network : MFNet[Array]
            A validated MFNet network.
        train_samples_per_node : list of Array
            Per-node training samples indexed by node id.
        train_values_per_node : list of Array
            Per-node training values indexed by node id.

        Returns
        -------
        MFNetGradientFitResult[Array]
            Result containing the fitted network and diagnostics.
        """
        bkd = self._bkd

        # Create loss
        loss = MFNetNegLogLikelihoodLoss(
            network, train_samples_per_node, train_values_per_node
        )

        nactive = loss.nvars()
        if nactive == 0:
            final_loss = float(bkd.to_numpy(loss(bkd.zeros((0, 1)))[0, 0]))
            return MFNetGradientFitResult(surrogate=network, loss_value=final_loss)

        # Get bounds from hyp_list
        bounds = network.hyp_list().get_active_bounds()

        optimizer = (
            self.default_optimizer() if self._optimizer is None else self._optimizer
        )
        init_guess = network.hyp_list().get_active_values()
        init_guess = bkd.reshape(init_guess, (-1, 1))

        result = optimizer.minimize(
            Formulation(BackendObjective(loss), bounds), Iterate(init_guess)
        )

        # Update network with optimal params
        optimal = result.optima()
        if optimal.ndim == 2:
            optimal = optimal[:, 0]
        network.hyp_list().set_active_values(optimal)
        network.sync_params()

        # Compute final loss
        final_loss = float(bkd.to_numpy(loss(optimal)[0, 0]))

        return MFNetGradientFitResult(
            surrogate=network,
            loss_value=final_loss,
            optimizer_result=result,
        )
