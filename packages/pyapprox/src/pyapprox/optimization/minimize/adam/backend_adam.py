"""Adam (Kingma & Ba, 2015) over a formulation's points, for backend
columns."""

from typing import Generic, Optional, Tuple, TypeVar

from pyapprox.functions.needs import Needs
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
    StopTestProtocol,
    stopped_message,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.util.backends.protocols import Array, Backend

M = TypeVar("M")

_VALUE = Needs()
_VALUE_GRADIENT = Needs(gradient=True)


class BackendAdam(Generic[Array]):
    """Adam, for objectives with a gradient and at most box bounds.

    Holds only options, so one instance serves any number of runs. Each
    iteration opens one point, at the current iterate, for its value and
    gradient, then takes Adam's step and clips it to the bounds. The
    iterate the last step reaches is opened once more, for its value only.
    The result is the evaluated iterate with the smallest value, paired
    with that value.

    The callback is told of each iterate the steps reach, with its value,
    once that value has been computed: iteration ``t`` reports the iterate
    after ``t`` steps.

    Parameters
    ----------
    bkd : Backend
        The backend of the design columns.
    lr : float
        The step size.
    beta1, beta2 : float
        The decay rates of the first and second moment estimates, in
        ``[0, 1)``.
    eps : float
        Added to the root of the second moment estimate.
    maxiter : int
        The most steps taken.
    gtol : float, optional
        When set, the run stops, successfully, at the first iterate whose
        gradient norm is at most ``gtol``, and taking ``maxiter`` steps
        without reaching it is a failure. When None there is no
        convergence test: taking ``maxiter`` steps is the requested stop,
        reported as success.

    Raises
    ------
    ValueError
        If ``lr``, ``eps`` or ``gtol`` is not positive, a decay rate is
        outside ``[0, 1)`` or ``maxiter`` is less than 1.
    """

    def __init__(
        self,
        bkd: Backend[Array],
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        maxiter: int = 500,
        gtol: Optional[float] = None,
    ) -> None:
        for name, value in (("lr", lr), ("eps", eps)):
            if not value > 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
        for name, value in (("beta1", beta1), ("beta2", beta2)):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must lie in [0, 1), got {value}")
        if maxiter < 1:
            raise ValueError(f"maxiter must be at least 1, got {maxiter}")
        if gtol is not None and not gtol > 0.0:
            raise ValueError(f"gtol must be positive, got {gtol}")
        self._bkd = bkd
        self._lr, self._beta1, self._beta2, self._eps = lr, beta1, beta2, eps
        self._maxiter, self._gtol = maxiter, gtol

    def _bounds(self, bounds: Optional[Array]) -> Optional[Tuple[Array, Array]]:
        """The lower and upper bound columns, or None when there are none."""
        if bounds is None:
            return None
        bkd = self._bkd
        lower, upper = bounds[:, 0:1], bounds[:, 1:2]
        if bkd.to_bool(bkd.any(lower > upper)):
            raise ValueError("a lower bound exceeds its upper bound")
        return lower, upper

    def minimize(
        self,
        formulation: Formulation[Array, Array],
        start: Iterate[Array, M],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> OptimizerResult[Array]:
        """Minimize from ``start``; ``nit`` is the number of steps taken.

        ``stop`` is asked after each iteration the callback hears except the
        last (the run ends there anyway, with its own outcome); when it says
        stop, the run ends with the best evaluated iterate so far.

        Raises
        ------
        ValueError
            If ``formulation`` has constraints, its objective gives no
            gradient, its bounds are inverted, or ``start`` does not fit it.
        """
        # The signature takes only unconstrained formulations, so mypy
        # refuses constraints; this refuses them from untyped callers.
        if formulation.constraints:
            raise ValueError(
                "Adam handles box bounds only; the formulation has "
                f"{len(formulation.constraints)} constraints"
            )
        objective = formulation.objective
        if not objective.capabilities().gradient:
            raise ValueError("Adam needs the objective's gradient; it gives none")
        formulation.check_start(start)
        bkd = self._bkd
        bounds = self._bounds(formulation.bounds)
        beta1, beta2, lr, eps = self._beta1, self._beta2, self._lr, self._eps
        x = start.x
        m = bkd.zeros_like(x)
        v = bkd.zeros_like(x)
        best_x, best_value = x, float("inf")
        for step in range(1, self._maxiter + 1):
            point = objective.at(x, _VALUE_GRADIENT)
            value = bkd.to_float(point.value()[0, 0])
            if value < best_value:
                best_x, best_value = x, value
            if step > 1:
                info = IterationInfo(x, step - 1, value)
                if callback is not None:
                    callback(info)
                if stop is not None and stop(info):
                    return OptimizerResult(
                        best_x, best_value, False, stopped_message(step - 1), step - 1
                    )
            grad = point.gradient()
            gtol = self._gtol
            if gtol is not None and bkd.to_bool(bkd.norm(grad) <= gtol):
                return OptimizerResult(
                    best_x,
                    best_value,
                    True,
                    f"gradient norm reached gtol = {gtol}",
                    step - 1,
                )
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad * grad
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            x = x - lr * m_hat / (bkd.sqrt(v_hat) + eps)
            if bounds is not None:
                x = bkd.clip(x, bounds[0], bounds[1])
        value = bkd.to_float(objective.at(x, _VALUE).value()[0, 0])
        if value < best_value:
            best_x, best_value = x, value
        if callback is not None:
            callback(IterationInfo(x, self._maxiter, value))
        if self._gtol is None:
            return OptimizerResult(
                best_x,
                best_value,
                True,
                "completed its iteration budget; no convergence test set",
                self._maxiter,
            )
        return OptimizerResult(
            best_x,
            best_value,
            False,
            f"took maxiter = {self._maxiter} steps without the gradient norm "
            f"reaching gtol = {self._gtol}",
            self._maxiter,
        )
