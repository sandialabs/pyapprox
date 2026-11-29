"""Two runs on one formulation, the second starting where the first ended."""

from typing import Generic, Never, Optional, Protocol, runtime_checkable

from typing_extensions import TypeVar

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
    StopTestProtocol,
)
from pyapprox.optimization.minimize.result import OptimizerResult

V = TypeVar("V")
A = TypeVar("A")
# Never by default: stages whose runs accept any constraint and multiplier
# types (Adam, L-BFGS-B) fix neither, and a chain of them then takes
# formulations without constraints and starts without multipliers.
C_contra = TypeVar("C_contra", contravariant=True, default=Never)
M = TypeVar("M", default=Never)


@runtime_checkable
class ChainedStageProtocol(Protocol[V, A, C_contra, M]):
    """The run each stage of ``Chained`` makes."""

    def minimize(
        self,
        formulation: Formulation[V, A, C_contra],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
        stop: Optional[StopTestProtocol[V]] = None,
    ) -> OptimizerResult[V, M]: ...


class _AfterFirstStage(Generic[V]):
    """Passes the second stage's reports on, numbered after the first's."""

    def __init__(self, callback: IterationCallbackProtocol[V], offset: int) -> None:
        self._callback, self._offset = callback, offset

    def __call__(self, info: IterationInfo[V]) -> None:
        self._callback(IterationInfo(info.x, info.nit + self._offset, info.value))


class _StopAfterFirstStage(Generic[V]):
    """Asks the stop test with the second stage's iterations numbered
    after the first's."""

    def __init__(self, stop: StopTestProtocol[V], offset: int) -> None:
        self._stop, self._offset = stop, offset

    def __call__(self, info: IterationInfo[V]) -> bool:
        return self._stop(IterationInfo(info.x, info.nit + self._offset, info.value))


class _RecordingStop(Generic[V]):
    """Asks the stop test and remembers whether it ever said stop."""

    def __init__(self, stop: StopTestProtocol[V]) -> None:
        self._stop = stop
        self._fired = False

    def fired(self) -> bool:
        return self._fired

    def __call__(self, info: IterationInfo[V]) -> bool:
        if self._stop(info):
            self._fired = True
        return self._fired


class Chained(Generic[V, A, C_contra, M]):
    """Runs ``first``, then ``second`` from the iterate ``first`` ended at.

    Typically a global or first-order method followed by a local one that
    refines its result. Holds only its stages, so one instance serves any
    number of runs.

    The callback hears both stages: the second stage's iterations are
    numbered after the first's ``nit``. The result is the second stage's
    (its iterate, value, success, message and multipliers), with ``nit``
    the iterations of both stages. A stop test is asked in both stages,
    with the same numbering; when it ends the first stage, the second does
    not run and the result is the first stage's.

    Parameters
    ----------
    first, second : ChainedStageProtocol
        The two stages.

    Raises
    ------
    TypeError
        If a stage does not satisfy ``ChainedStageProtocol``.
    """

    def __init__(
        self,
        first: ChainedStageProtocol[V, A, C_contra, M],
        second: ChainedStageProtocol[V, A, C_contra, M],
    ) -> None:
        for name, stage in (("first", first), ("second", second)):
            if not isinstance(stage, ChainedStageProtocol):
                raise TypeError(
                    f"{name} must satisfy ChainedStageProtocol, got "
                    f"{type(stage).__name__}"
                )
        self._first, self._second = first, second

    def minimize(
        self,
        formulation: Formulation[V, A, C_contra],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
        stop: Optional[StopTestProtocol[V]] = None,
    ) -> OptimizerResult[V, M]:
        """Minimize from ``start`` with both stages; ``stop`` can end the
        run after any iteration of either."""
        recording = None if stop is None else _RecordingStop(stop)
        first = self._first.minimize(
            formulation, start, callback=callback, stop=recording
        )
        if recording is not None and recording.fired():
            return first
        offset = first.nit()
        second = self._second.minimize(
            formulation,
            first.iterate(),
            callback=None if callback is None else _AfterFirstStage(callback, offset),
            stop=None if stop is None else _StopAfterFirstStage(stop, offset),
        )
        return OptimizerResult(
            second.optima(),
            second.fun(),
            second.success(),
            second.message(),
            first.nit() + second.nit(),
            second.multipliers(),
        )
