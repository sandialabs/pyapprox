"""What to minimize, and subject to what."""

from dataclasses import dataclass
from typing import Generic, Optional, Tuple, TypeVar

from pyapprox.optimization.points import PointObjectiveProtocol

V = TypeVar("V")
A = TypeVar("A")
C = TypeVar("C")


@dataclass(frozen=True)
class Formulation(Generic[V, A, C]):
    """An objective with its bounds and constraints.

    The type parameters are inferred from the fields: ``V`` and ``A`` are
    the objective's design-space vector and scalar types, ``C`` the
    constraint type. Each optimizer checks that it accepts ``C``.

    Attributes
    ----------
    objective : PointObjectiveProtocol
        The scalar objective.
    bounds : V, optional
        A block of two columns of the design space: the lower bounds, then
        the upper bounds, with infinite entries where a variable is
        unbounded. None when no variable is bounded. Each optimizer checks
        that the lower bounds do not exceed the upper ones, since the
        design space has no entrywise comparison.
    constraints : tuple
        The constraints, empty when there are none.

    Raises
    ------
    TypeError
        If ``objective`` does not satisfy ``PointObjectiveProtocol`` or
        ``constraints`` is not a tuple.
    ValueError
        If ``bounds`` is not a block of two columns of the design space.
    """

    objective: PointObjectiveProtocol[V, A]
    bounds: Optional[V] = None
    constraints: Tuple[C, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.objective, PointObjectiveProtocol):
            raise TypeError(
                "objective must satisfy PointObjectiveProtocol, got "
                f"{type(self.objective).__name__}"
            )
        if not isinstance(self.constraints, tuple):
            raise TypeError(
                f"constraints must be a tuple, got {type(self.constraints).__name__}"
            )
        if self.bounds is not None:
            # The space refuses a block with the wrong number of rows.
            ncols = self.objective.space().ncols(self.bounds)
            if ncols != 2:
                raise ValueError(
                    f"bounds must have two columns (lower, upper), got {ncols}"
                )
