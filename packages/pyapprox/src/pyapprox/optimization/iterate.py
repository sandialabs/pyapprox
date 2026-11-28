"""Where an optimizer run starts, and where it ends."""

from dataclasses import dataclass
from typing import Generic, Never, Optional, Tuple

from typing_extensions import TypeVar

V = TypeVar("V")
# Never by default: an iterate built without multipliers has none, and
# still fits a run whose constraints have multipliers of any type.
M_co = TypeVar("M_co", covariant=True, default=Never)


@dataclass(frozen=True)
class Iterate(Generic[V, M_co]):
    """A design vector with, optionally, a multiplier per constraint.

    A run starts from one and its result ends at one, so the end of one
    run is the start of the next.

    Attributes
    ----------
    x : V
        The design vector, one column of the design space.
    multipliers : tuple, optional
        One block per constraint, in the formulation's order. None when
        there are no multipliers to start from (or the method gives none).
    """

    x: V
    multipliers: Optional[Tuple[M_co, ...]] = None
