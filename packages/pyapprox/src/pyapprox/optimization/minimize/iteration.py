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


@runtime_checkable
class StopTestProtocol(Protocol[V]):
    """Decides after each iteration whether to end the run: True stops it.

    An optimizer that can end a run between iterations takes one as
    ``minimize(..., stop=...)`` and consults it after its callback, with
    the same information. A run it ends reports ``success`` False, since
    the optimizer's own convergence tests were not met, and a message
    naming the stop test. Optimizers that cannot end a run between
    iterations take no ``stop`` argument, so passing one is a type error.
    """

    def __call__(self, info: IterationInfo[V]) -> bool: ...


def stopped_message(nit: int) -> str:
    """The message of a run a stop test ended after iteration ``nit``."""
    return f"stopped by the stop test after iteration {nit}"
