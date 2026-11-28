"""What an optimizer reads of an objective: points opened at an iterate.

An optimizer opens a point at ``x`` with the needs it will ask of it,
then reads the value, gradient and Hessian-vector products from that
point. The point keeps what those requests share, so a value, a gradient
and several Hessian products at one ``x`` need one evaluation of what
they have in common. Nothing is matched by comparing iterates.

``V`` is the vector type of the design space and ``A`` its scalar type,
the type its inner products return (see
:class:`~pyapprox.linalg.operators.protocols.InnerProductSpaceProtocol`);
for backend arrays both are ``Array`` and a scalar has shape ``(1, 1)``.
"""

from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

from pyapprox.functions.needs import Needs
from pyapprox.linalg.operators.protocols import InnerProductSpaceProtocol

V = TypeVar("V")
A_co = TypeVar("A_co", covariant=True)


@dataclass(frozen=True)
class PointCapabilities:
    """The most a point of an objective can provide, fixed when the
    objective is built.

    Attributes
    ----------
    gradient : bool
        Whether a point can give its gradient.
    hvp : bool
        Whether a point can give Hessian-vector products.
    """

    gradient: bool
    hvp: bool

    def covers(self, needs: Needs) -> bool:
        """Whether a point can answer every request in ``needs``.

        A point is scalar-valued, so a declared tangent is never covered:
        for a scalar objective it is the gradient applied to a direction.
        """
        if needs.tangent:
            return False
        return (not needs.gradient or self.gradient) and (not needs.hvp or self.hvp)


@runtime_checkable
class PointProtocol(Protocol[V, A_co]):
    """A scalar objective opened at one iterate."""

    def x(self) -> V:
        """The iterate, a copy taken when the point was opened."""
        ...

    def value(self) -> A_co:
        """The objective's value, a scalar of the design space."""
        ...

    def gradient(self) -> V:
        """The gradient, a vector of the design space."""
        ...

    def hvp(self, vecs: V) -> V:
        """The Hessian applied to each column of ``vecs``."""
        ...

    def is_current(self) -> bool:
        """Whether what the point holds still belongs to its objective:
        False once a later evaluation has moved state the point reads."""
        ...


@runtime_checkable
class PointObjectiveProtocol(Protocol[V, A_co]):
    """A scalar objective an optimizer opens points of."""

    def space(self) -> InnerProductSpaceProtocol[V, A_co]:
        """The design space."""
        ...

    def capabilities(self) -> PointCapabilities:
        """What a point can provide."""
        ...

    def at(self, x: V, needs: Needs) -> PointProtocol[V, A_co]:
        """Open a point at ``x`` that will be asked ``needs``.

        Raises
        ------
        ValueError
            If ``needs`` asks for more than :meth:`capabilities` covers.
        """
        ...
