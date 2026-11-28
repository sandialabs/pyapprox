"""What an optimizer reports after each iteration, and the observer it
reports to."""

from dataclasses import dataclass
from typing import Generic, Optional, Protocol, TypeVar, runtime_checkable

V = TypeVar("V")


@dataclass(frozen=True)
class IterationInfo(Generic[V]):
    """What the library reports after an iteration.

    Attributes
    ----------
    x : V, optional
        The library's current iterate, when the library exposes it in the
        design space (ROL does not while it optimizes over a reduced space
        for projected linear equalities).
    nit : int
        Iterations completed, counting from 1.
    value : float, optional
        The objective at the iterate, when the library reports it.
    """

    x: Optional[V]
    nit: int
    value: Optional[float]


@runtime_checkable
class IterationCallbackProtocol(Protocol[V]):
    """Observes a run after each iteration; it cannot stop the run."""

    def __call__(self, info: IterationInfo[V]) -> None: ...
