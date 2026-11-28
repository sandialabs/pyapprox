"""A point objective read as a function of sample columns.

Opens a fresh point at every sample, so a consumer of functions, such as
:class:`~pyapprox.functions.derivative_checks.derivative_checker.DerivativeChecker`,
checks the values and derivatives that points give.
"""

from typing import Generic, List

from pyapprox.functions._field_types import validate_sample, validate_samples
from pyapprox.functions.derivatives import Derivatives
from pyapprox.functions.needs import Needs
from pyapprox.optimization.points import PointObjectiveProtocol
from pyapprox.util.backends.protocols import Array, Backend

_VALUE = Needs()
_GRADIENT = Needs(value=False, gradient=True)
_HVP = Needs(value=False, hvp=True)


class PointObjectiveFunction(Generic[Array]):
    """A scalar point objective on backend columns, as a function.

    Each evaluation opens its own point, declaring only what it asks,
    so nothing is reused between calls. The ``Derivatives`` bundle has a
    jacobian when points give a gradient, and an hvp when they give
    Hessian products.

    Parameters
    ----------
    objective : PointObjectiveProtocol
        The point objective, its design space backend columns.
    bkd : Backend
        The backend of those columns.

    Raises
    ------
    TypeError
        If ``objective`` does not satisfy ``PointObjectiveProtocol``.
    """

    def __init__(
        self, objective: PointObjectiveProtocol[Array, Array], bkd: Backend[Array]
    ) -> None:
        if not isinstance(objective, PointObjectiveProtocol):
            raise TypeError(
                "objective must satisfy PointObjectiveProtocol, got "
                f"{type(objective).__name__}"
            )
        self._objective, self._bkd = objective, bkd
        self._nvars = objective.space().descriptor().size
        capabilities = objective.capabilities()
        if not capabilities.gradient:
            self._derivatives: Derivatives[Array] = Derivatives.none()
        elif capabilities.hvp:
            self._derivatives = Derivatives.second_order(self._jacobian, self._hvp)
        else:
            self._derivatives = Derivatives.first_order(self._jacobian)

    def bkd(self) -> Backend[Array]:
        return self._bkd

    def nvars(self) -> int:
        return self._nvars

    def nqoi(self) -> int:
        return 1

    def __call__(self, samples: Array) -> Array:
        """The value at each sample. Shape: ``(1, nsamples)``."""
        validate_samples(self._nvars, samples)
        values: List[Array] = [
            self._objective.at(samples[:, k : k + 1], _VALUE).value()
            for k in range(samples.shape[1])
        ]
        return self._bkd.hstack(values)

    def _jacobian(self, sample: Array) -> Array:
        validate_sample(self._nvars, sample)
        return self._objective.at(sample, _GRADIENT).gradient().T

    def _hvp(self, sample: Array, vec: Array) -> Array:
        validate_sample(self._nvars, sample)
        return self._objective.at(sample, _HVP).hvp(vec)

    def derivatives(self) -> Derivatives[Array]:
        """A jacobian and hvp as the points provide them."""
        return self._derivatives
