"""An objective's Hessian at one iterate, applied through one point."""

from typing import Generic, TypeVar

from pyapprox.functions.needs import Needs
from pyapprox.optimization.points import PointObjectiveProtocol

V = TypeVar("V")
A = TypeVar("A")

_HVP = Needs(value=False, hvp=True)


class PointHessian(Generic[V, A]):
    """The Hessian of ``objective`` at ``x``, applied by a point held for
    every product.

    An optimizer may keep applying the Hessian at an iterate while it
    evaluates trial points (trust-constr after a rejected step, ROL's
    ``hessVec`` between a Temp and an Accept). A trial point may move state
    the held point reads; a product then reopens a point at the same
    iterate rather than read a stale one. Nothing compares iterates.

    Parameters
    ----------
    objective : PointObjectiveProtocol
        The objective; its points must give Hessian products.
    x : V
        The iterate, one column of the design space.

    Raises
    ------
    ValueError
        If ``objective``'s points cannot give Hessian products.
    """

    def __init__(self, objective: PointObjectiveProtocol[V, A], x: V) -> None:
        if not objective.capabilities().hvp:
            raise ValueError("objective's points give no Hessian products")
        self._objective, self._x = objective, x
        self._point = objective.at(x, _HVP)

    def apply(self, vecs: V) -> V:
        """The Hessian applied to each column of ``vecs``."""
        if not self._point.is_current():
            self._point = self._objective.at(self._x, _HVP)
        return self._point.hvp(vecs)
