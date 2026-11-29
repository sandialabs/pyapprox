"""Tests of Chained over formulations."""

from typing import Generic, List, Never, Optional

import pytest

from pyapprox.optimization.backend_objective import BackendObjective
from pyapprox.optimization.formulation import Formulation
from pyapprox.optimization.iterate import Iterate
from pyapprox.optimization.minimize.adam.adam_optimizer import AdamOptimizer
from pyapprox.optimization.minimize.adam.backend_adam import BackendAdam
from pyapprox.optimization.minimize.chained.chained import Chained
from pyapprox.optimization.minimize.chained.chained_optimizer import (
    ChainedOptimizer,
)
from pyapprox.optimization.minimize.iteration import (
    IterationCallbackProtocol,
    IterationInfo,
    StopTestProtocol,
    stopped_message,
)
from pyapprox.optimization.minimize.result import OptimizerResult
from pyapprox.optimization.minimize.scipy.coordinates import BackendCoordinates
from pyapprox.optimization.minimize.scipy.lbfgsb import LBFGSBOptimizer
from pyapprox.optimization.minimize.scipy.scipy_lbfgsb import ScipyLBFGSB
from pyapprox.util.backends.protocols import Array, Backend
from tests._helpers.optimizer_fixtures import CallbackRecorder, Rosenbrock, StopAt

BOX = [[-2.0, 2.0], [-2.0, 2.0]]


class _Stage(Generic[Array]):
    """A stage that records its start, reports ``nit`` iterations and ends
    at a fixed iterate with fixed multipliers, or earlier when the stop
    test says so."""

    def __init__(self, bkd: Backend[Array], end: float, nit: int) -> None:
        self._bkd, self._end, self._nit = bkd, end, nit
        self.starts: List[Iterate[Array, Array]] = []

    def minimize(
        self,
        formulation: Formulation[Array, Array, Never],
        start: Iterate[Array, Array],
        *,
        callback: Optional[IterationCallbackProtocol[Array]] = None,
        stop: Optional[StopTestProtocol[Array]] = None,
    ) -> OptimizerResult[Array, Array]:
        self.starts.append(start)
        x = self._bkd.full((2, 1), self._end)
        for nit in range(1, self._nit + 1):
            info = IterationInfo(x, nit, self._end)
            if callback is not None:
                callback(info)
            if stop is not None and stop(info):
                return OptimizerResult(
                    x, self._end, False, stopped_message(nit), nit, (x,)
                )
        return OptimizerResult(
            x, self._end, self._end > 0, f"stage {self._end}", self._nit, (x,)
        )


class TestChained:
    def test_adam_then_lbfgsb_matches_todays_chained(self, bkd: Backend[Array]) -> None:
        bounds = bkd.asarray(BOX)
        x0 = bkd.asarray([[-1.2], [1.0]])
        old_chained: ChainedOptimizer[Array] = ChainedOptimizer(
            AdamOptimizer[Array](lr=1e-2, maxiter=100), LBFGSBOptimizer[Array]()
        )
        old = old_chained.bind(Rosenbrock(bkd, 2), bounds).minimize(x0)
        chained = Chained(
            BackendAdam(bkd, lr=1e-2, maxiter=100), ScipyLBFGSB(BackendCoordinates(bkd))
        )
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        new = chained.minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2)), bounds),
            Iterate(x0),
            callback=recorder,
        )
        assert new.success() and new.nit() > 100
        bkd.assert_allclose(new.optima(), bkd.asarray([[1.0], [1.0]]), atol=1e-5)
        bkd.assert_allclose(new.optima(), old.optima(), atol=1e-5)
        assert [info.nit for info in recorder.infos] == list(range(1, new.nit() + 1))

    def test_second_starts_where_first_ended(self, numpy_bkd: Backend[Array]) -> None:
        """The second stage starts from the first's iterate and multipliers;
        the result is the second's, with both stages' iterations."""
        bkd = numpy_bkd
        first, second = _Stage(bkd, 3.0, 2), _Stage(bkd, -1.0, 3)
        recorder: CallbackRecorder[Array] = CallbackRecorder()
        objective = BackendObjective(Rosenbrock(bkd, 2))
        result = Chained(first, second).minimize(
            Formulation(objective), Iterate(bkd.zeros((2, 1))), callback=recorder
        )
        start = second.starts[0]
        bkd.assert_allclose(start.x, bkd.full((2, 1), 3.0))
        assert start.multipliers is not None
        bkd.assert_allclose(start.multipliers[0], bkd.full((2, 1), 3.0))
        assert not result.success() and result.message() == "stage -1.0"
        assert result.fun() == -1.0 and result.nit() == 5
        multipliers = result.multipliers()
        assert multipliers is not None
        bkd.assert_allclose(multipliers[0], bkd.full((2, 1), -1.0))
        assert [info.nit for info in recorder.infos] == [1, 2, 3, 4, 5]
        assert [info.value for info in recorder.infos] == [3.0] * 2 + [-1.0] * 3

    def test_without_callback(self, numpy_bkd: Backend[Array]) -> None:
        bkd = numpy_bkd
        second = _Stage(bkd, 1.0, 1)
        result = Chained(_Stage(bkd, 2.0, 1), second).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2))),
            Iterate(bkd.zeros((2, 1))),
        )
        assert result.nit() == 2 and len(second.starts) == 1

    def test_stop_in_the_first_stage_skips_the_second(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        bkd = numpy_bkd
        second = _Stage(bkd, -1.0, 3)
        stop: StopAt[Array] = StopAt(1)
        result = Chained(_Stage(bkd, 3.0, 2), second).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2))),
            Iterate(bkd.zeros((2, 1))),
            stop=stop,
        )
        assert second.starts == []
        assert not result.success() and result.message() == stopped_message(1)
        assert result.nit() == 1 and result.fun() == 3.0

    def test_stop_in_the_second_stage_sees_chained_numbering(
        self, numpy_bkd: Backend[Array]
    ) -> None:
        """First stage: 2 iterations; the stop test asked in the second
        sees 3 and 4 and stops at 4."""
        bkd = numpy_bkd
        stop: StopAt[Array] = StopAt(4)
        result = Chained(_Stage(bkd, 3.0, 2), _Stage(bkd, -1.0, 3)).minimize(
            Formulation(BackendObjective(Rosenbrock(bkd, 2))),
            Iterate(bkd.zeros((2, 1))),
            stop=stop,
        )
        assert [info.nit for info in stop.infos] == [1, 2, 3, 4]
        assert not result.success() and result.nit() == 4

    def test_refuses_a_stage_without_minimize(self, numpy_bkd: Backend[Array]) -> None:
        with pytest.raises(TypeError, match="second must satisfy"):
            Chained(_Stage(numpy_bkd, 1.0, 1), "not a stage")  # type: ignore[arg-type]
