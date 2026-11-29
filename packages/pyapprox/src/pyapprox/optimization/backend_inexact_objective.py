"""Points of an objective that can be evaluated to a requested accuracy,
given as a function of backend sample columns."""

from typing import Generic, Optional

from pyapprox.functions._field_types import validate_sample
from pyapprox.functions.derivatives import InexactSuite
from pyapprox.functions.needs import Needs
from pyapprox.functions.protocols.objective import ObjectiveProtocol
from pyapprox.linalg.backend_dense import BackendVectorSpace
from pyapprox.optimization.backend_objective import BackendObjective, BackendPoint
from pyapprox.optimization.points import PointCapabilities
from pyapprox.util.backends.protocols import Array, Backend


class BackendInexactPoint(Generic[Array]):
    """A :class:`BackendInexactObjective` opened at one sample, evaluated
    to the accuracy each request asks.

    A value or gradient is kept with the tolerance it was computed to and
    reused for any request whose tolerance is no smaller; a request for a
    smaller tolerance computes it again. The tolerance is passed to the
    objective's inexact suite unchanged: what it means, a value of 0 or a
    huge one included, is the suite's to define.
    """

    def __init__(self, suite: InexactSuite[Array], x: Array) -> None:
        self._suite, self._x = suite, x
        self._value: Optional[Array] = None
        self._value_tol = float("inf")
        self._gradient: Optional[Array] = None
        self._gradient_tol = float("inf")

    def x(self) -> Array:
        """The sample. Shape: ``(nvars, 1)``."""
        return self._x

    def value(self, tol: float) -> Array:
        """The objective's value to within ``tol``. Shape: ``(1, 1)``."""
        if self._value is None or tol < self._value_tol:
            self._value, self._value_tol = self._suite.value(self._x, tol), tol
        return self._value

    def gradient(self, tol: float) -> Array:
        """The gradient to within ``tol``. Shape: ``(nvars, 1)``.

        Raises
        ------
        ValueError
            If the objective's inexact suite has no jacobian.
        """
        jacobian = self._suite.jacobian
        if jacobian is None:
            raise ValueError("the objective's inexact suite has no jacobian")
        if self._gradient is None or tol < self._gradient_tol:
            self._gradient, self._gradient_tol = jacobian(self._x, tol).T, tol
        return self._gradient

    def is_current(self) -> bool:
        """Always True: the point holds no solver state."""
        return True


class BackendInexactObjective(Generic[Array]):
    """A scalar objective whose points can be evaluated to a requested
    accuracy, through its ``Derivatives`` bundle's inexact suite.

    It is also an exact point objective: :meth:`at` opens the points
    :class:`~pyapprox.optimization.backend_objective.BackendObjective`
    would, from the objective's own evaluation (an inexact producer's
    exact evaluation, ``tol = 0`` for ``InexactWrapper``), so an exact
    optimizer can run on it too. :meth:`at_inexact` opens points that
    take a tolerance per request.

    Parameters
    ----------
    objective : ObjectiveProtocol
        The objective, with ``nqoi() == 1`` and an inexact suite in its
        ``Derivatives`` bundle.

    Raises
    ------
    TypeError
        If ``objective`` does not satisfy ``ObjectiveProtocol``.
    ValueError
        If ``objective.nqoi()`` is not 1, or its bundle has no inexact
        suite.
    """

    def __init__(self, objective: ObjectiveProtocol[Array]) -> None:
        self._exact = BackendObjective(objective)
        suite = objective.derivatives().inexact
        if suite is None:
            raise ValueError(
                f"{type(objective).__name__}'s Derivatives bundle has no inexact suite"
            )
        self._objective, self._suite = objective, suite

    def bkd(self) -> Backend[Array]:
        """The backend of the objective's columns."""
        return self._objective.bkd()

    def space(self) -> BackendVectorSpace[Array]:
        """The design space: columns of ``nvars`` entries."""
        return self._exact.space()

    def capabilities(self) -> PointCapabilities:
        """What an exact point can provide (see ``BackendObjective``)."""
        return self._exact.capabilities()

    def at(self, x: Array, needs: Needs) -> BackendPoint[Array]:
        """Open an exact point at a copy of ``x``, shape ``(nvars, 1)``."""
        return self._exact.at(x, needs)

    def inexact_gradient(self) -> bool:
        """Whether an inexact point can give its gradient (the suite has a
        jacobian)."""
        return self._suite.jacobian is not None

    def at_inexact(self, x: Array) -> BackendInexactPoint[Array]:
        """Open an inexact point at a copy of ``x``, shape ``(nvars, 1)``.

        Raises
        ------
        ValueError
            If ``x`` has the wrong shape.
        """
        validate_sample(self._objective.nvars(), x)
        return BackendInexactPoint(self._suite, self.bkd().copy(x))
