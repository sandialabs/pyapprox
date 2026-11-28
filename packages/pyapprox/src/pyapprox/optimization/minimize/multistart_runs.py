"""Runs from several starts on one formulation, keeping the best."""

from typing import Generic, Never, Optional, Protocol, runtime_checkable

import numpy as np
from typing_extensions import TypeVar

from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.util.backends.protocols import Array, Backend

V = TypeVar("V")
A = TypeVar("A")
C = TypeVar("C")
# Never by default: stages whose runs accept any constraint and multiplier
# types fix neither, and the runs then take formulations without
# constraints and starts without multipliers.
C_contra = TypeVar("C_contra", contravariant=True, default=Never)
M = TypeVar("M", default=Never)


@runtime_checkable
class MultiStartStageProtocol(Protocol[V, A, C_contra, M]):
    """The run ``MultiStart`` makes from each start."""

    def minimize(
        self,
        formulation: Formulation[V, A, C_contra],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
    ) -> OptimizerResult[V, M]: ...


@runtime_checkable
class StartSamplerProtocol(Protocol[V, A, C_contra]):
    """Draws one start for a formulation."""

    def __call__(
        self, formulation: Formulation[V, A, C_contra], rng: np.random.Generator
    ) -> V:
        """One column of the design space, from ``rng``'s stream."""
        ...


class UniformStarts(Generic[Array]):
    """Starts drawn uniformly in a formulation's box bounds, as
    ``lb + u (ub - lb)`` with ``u`` uniform in ``[0, 1)``.

    The draws do not respect constraints; a formulation with constraints
    that the starts should satisfy (a simplex, say) needs its own sampler.

    Parameters
    ----------
    bkd : Backend
        The backend of the design columns.
    """

    def __init__(self, bkd: Backend[Array]) -> None:
        self._bkd = bkd

    def __call__(
        self, formulation: Formulation[Array, Array, C], rng: np.random.Generator
    ) -> Array:
        """A column of shape ``(nvars, 1)`` inside the bounds.

        Raises
        ------
        ValueError
            If the formulation has no bounds, or a bound is infinite.
        """
        bkd = self._bkd
        bounds = formulation.bounds
        if bounds is None or not bkd.to_bool(bkd.all(bkd.isfinite(bounds))):
            raise ValueError(
                "uniform starts need finite bounds on every variable; give "
                "MultiStart another sampler for unbounded variables"
            )
        lower, upper = bounds[:, 0:1], bounds[:, 1:2]
        u = bkd.asarray(rng.uniform(size=(bounds.shape[0], 1)))
        return lower + u * (upper - lower)


class _AfterEarlierRuns(Generic[V]):
    """Passes a run's reports on, numbered after the earlier runs'."""

    def __init__(self, callback: IterationCallbackProtocol[V], offset: int) -> None:
        self._callback, self._offset = callback, offset

    def __call__(self, info: IterationInfo[V]) -> None:
        self._callback(IterationInfo(info.x, info.nit + self._offset, info.value))


class MultiStart(Generic[V, A, C_contra, M]):
    """Runs ``optimizer`` from ``nstarts`` starts and keeps the run that
    ends with the smallest value.

    The first run starts from the caller's start; the other ``nstarts - 1``
    start from the sampler's draws, without multipliers. Each ``minimize``
    seeds a new generator from ``seed``, so repeated runs draw the same
    starts. Holds only options, so one instance serves any number of runs.

    The callback hears every run, its iterations numbered after the
    earlier runs'. The result is the best run's (iterate, value, success,
    message and multipliers), with ``nit`` the iterations of all runs. A
    run that failed can be the best one; its result says so.

    Parameters
    ----------
    optimizer : MultiStartStageProtocol
        The run made from each start.
    nstarts : int
        The number of runs, at least 1.
    sampler : StartSamplerProtocol
        Draws the starts after the first (:class:`UniformStarts` for
        backend columns in finite bounds).
    seed : int, optional
        Seeds the generator the sampler draws from.

    Raises
    ------
    ValueError
        If ``nstarts`` is less than 1.
    TypeError
        If ``optimizer`` or ``sampler`` does not satisfy its protocol.
    """

    def __init__(
        self,
        optimizer: MultiStartStageProtocol[V, A, C_contra, M],
        nstarts: int,
        *,
        sampler: StartSamplerProtocol[V, A, C_contra],
        seed: Optional[int] = None,
    ) -> None:
        if nstarts < 1:
            raise ValueError(f"nstarts must be at least 1, got {nstarts}")
        if not isinstance(optimizer, MultiStartStageProtocol):
            raise TypeError(
                "optimizer must satisfy MultiStartStageProtocol, got "
                f"{type(optimizer).__name__}"
            )
        if not isinstance(sampler, StartSamplerProtocol):
            raise TypeError(
                "sampler must satisfy StartSamplerProtocol, got "
                f"{type(sampler).__name__}"
            )
        self._optimizer, self._nstarts = optimizer, nstarts
        self._sampler, self._seed = sampler, seed

    def minimize(
        self,
        formulation: Formulation[V, A, C_contra],
        start: Iterate[V, M],
        *,
        callback: Optional[IterationCallbackProtocol[V]] = None,
    ) -> OptimizerResult[V, M]:
        """Minimize from ``start`` and ``nstarts - 1`` drawn starts."""
        rng = np.random.default_rng(self._seed)
        starts = [start] + [
            Iterate(self._sampler(formulation, rng)) for _ in range(self._nstarts - 1)
        ]
        best: Optional[OptimizerResult[V, M]] = None
        nit = 0
        for run_start in starts:
            result = self._optimizer.minimize(
                formulation,
                run_start,
                callback=(
                    None if callback is None else _AfterEarlierRuns(callback, nit)
                ),
            )
            nit += result.nit()
            if best is None or result.fun() < best.fun():
                best = result
        if best is None:
            raise RuntimeError("no run was made")
        return OptimizerResult(
            best.optima(),
            best.fun(),
            best.success(),
            best.message(),
            nit,
            best.multipliers(),
        )
