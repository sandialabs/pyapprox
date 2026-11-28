"""What to minimize, and subject to what."""

from dataclasses import dataclass
from typing import Generic, Never, Optional, Tuple

from typing_extensions import TypeVar

from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.points import PointObjectiveProtocol

V = TypeVar("V")
A = TypeVar("A")
# Never by default: a formulation built without constraints has none, and
# still fits an optimizer that accepts constraints of some type.
C_co = TypeVar("C_co", covariant=True, default=Never)
M = TypeVar("M")


@dataclass(frozen=True)
class Formulation(Generic[V, A, C_co]):
    """An objective with its bounds and constraints.

    The type parameters are inferred from the fields: ``V`` and ``A`` are
    the objective's design-space vector and scalar types, ``C_co`` the
    constraint type (``Never`` without constraints). Each optimizer checks
    that it accepts ``C_co``.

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
    constraints: Tuple[C_co, ...] = ()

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

    def check_start(self, start: Iterate[V, M]) -> None:
        """Refuse a start that does not fit this formulation.

        Raises
        ------
        TypeError
            If ``start`` is not an ``Iterate``.
        ValueError
            If ``start.x`` is not one column of the design space, or its
            multipliers are not one block per constraint.
        """
        if not isinstance(start, Iterate):
            raise TypeError(f"start must be an Iterate, got {type(start).__name__}")
        # The space refuses a vector with the wrong number of rows.
        ncols = self.objective.space().ncols(start.x)
        if ncols != 1:
            raise ValueError(f"start.x must be one column, got {ncols}")
        multipliers = start.multipliers
        if multipliers is not None and len(multipliers) != len(self.constraints):
            raise ValueError(
                f"start has {len(multipliers)} multiplier blocks for "
                f"{len(self.constraints)} constraints"
            )
